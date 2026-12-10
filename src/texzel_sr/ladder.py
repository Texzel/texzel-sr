"""The out of memory ladder (texzel docs/plan-hardware-profiles.md, section 7).

A GPU stage that runs out of memory used to end the whole job with HTTP 500. Now each stage climbs one rung at a time:

    rung 0  first    the stage as asked
    rung 1  retry    wait RETRY_WAIT_S (an idle model of another group may be leaving the card), then the same model once more
    rung 2  smaller  the next smaller model of the stage (speakers: embedding batch 4, then 1; text and speech: the model named
                     in the environment, if any)
    rung 3  cpu      the same stage on the processor
    rung 4  wait     nothing left to try: NoRoom is raised and the router answers HTTP 503 "no room" with state
                     "waiting_for_gpu". The caller still holds the recording (Texzel stores the audio before any GPU work) and
                     asks again later. Nothing is deleted and nothing is forced: no unload, no kill, no step past a lease.

"No room" is read from the reply of an upstream model (`check`): an out of memory line in its body, the exit code 75 that
scripts/gpu-guard.sh gives when it refuses to start a model, a 503 "no room" of a nested router, or a model that "exited
prematurely" while the free VRAM is under the stage's need. Any other error is not an out of memory error and is never retried
here. Standard library only.
"""

import os
import re
import threading
import time
from collections import namedtuple

RETRY_WAIT_S = 10.0
RUNGS = ("first", "retry", "smaller", "cpu", "wait")   # the number of a rung is its index
BREAKER_COUNT, BREAKER_WINDOW_S = 3, 3600.0   # three out of memory errors on one stage in one hour: the setup does not fit

OOM = re.compile(r"out of memory|cudamalloc failed|cuda_error_out_of_memory|failed to allocate|alloc_buffer.{0,60}failed|"
                 r"outofmemoryerror|memoryerror|batch_size.{0,40}too large|exit(?:ed)? (?:status|code) 75|no room", re.I)
PREMATURE = re.compile(r"exited prematurely|exited unexpectedly|exit status \d+", re.I)

# MB a stage needs: the start conditions of profiles/budgets.toml (measured peaks plus about 5 percent), the same numbers as the gpu-guard budgets in
# templates/llama-swap/llama-swap.yaml (tests/test_budgets.py keeps them equal)
NEED_MB = {"speakers": 1000, "omniasr": 2800, "cohere": 1950, "auto": 2800, "gemma4-e4b": 3350, "gemma4-e2b": 2000, "omniasr-1b": 2300, "parakeet-gpu": 1500}
# The smaller models of rung 2 (ASR_SMALLER_MODEL, TRANSLATE_SMALLER_MODEL) have their own guard budgets: name them, for example
# LADDER_NEED_MB="omniasr-1b=2200,gemma4-e2b=2500". Without it a refusal of such a model ("exited prematurely") was not read as "no
# room", the ladder stopped there with a 500 and never reached the processor (found on the box 2026-11-28, W5). A model that is named
# nowhere is judged against LADDER_DEFAULT_NEED_MB, the smallest guard budget.
for _pair in os.environ.get("LADDER_NEED_MB", "").split(","):
    _name, _, _mb = _pair.partition("=")
    if _name.strip() and _mb.strip().isdigit():
        NEED_MB[_name.strip()] = int(_mb)
DEFAULT_NEED_MB = int(os.environ.get("LADDER_DEFAULT_NEED_MB", "1500"))

Outcome = namedtuple("Outcome", "result rung rung_name model")


class NoRoom(Exception):
    """An upstream model had no room on the card (see `check`), or the ladder ran out of rungs (then `report` is set)."""

    def __init__(self, message, stage="", report=None):
        super().__init__(message)
        self.stage, self.report = stage, report


def is_no_room(status, body, free_mb=None, need_mb=None):
    """True when an upstream reply says the card had no room. `body` is bytes or text."""
    if status < 500:
        return False
    text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body)
    if OOM.search(text):
        return True
    # A model behind gpu-guard that "exited prematurely" was refused by the guard or ran out of memory while it loaded. The card may have
    # room again by the time this reply is read (a short squeeze, 2026-11-28, W5), so the free memory is not asked: judging it "some
    # other fault" turned the refusal into a plain error that nothing acted on. The ladder retries after a wait, so a fault that is not
    # about memory costs one retry, not a lost job.
    return bool(PREMATURE.search(text))


def check(status, body, model="", free_fn=None):
    """Raise NoRoom when a reply of `model` is a no room reply; do nothing otherwise."""
    if status < 500:
        return
    free = free_fn() if free_fn else None
    if is_no_room(status, body, free, NEED_MB.get(model, DEFAULT_NEED_MB)):
        text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body)
        raise NoRoom(f"{model or 'a model'} has no room on the card ({status}: {text[:160]})", stage=model)


def no_room_reply(exc):
    """(status, dict) the router sends for a NoRoom: 503, so the caller keeps the recording and tries later."""
    out = {"error": "no room", "code": "no_room", "state": "waiting_for_gpu", "retry_after_s": 600, "detail": str(exc)}
    if getattr(exc, "report", None):
        out["ladder"] = exc.report
    return 503, out


class Journal:
    """What the ladder did during one job, newest last. Safe to share between the worker threads of a job."""

    def __init__(self):
        self.lock, self.steps = threading.Lock(), []

    def add(self, step):
        with self.lock:
            self.steps.append(step)

    def rung(self):
        with self.lock:
            return max((s["rung"] for s in self.steps), default=0)

    def report(self):
        with self.lock:
            steps = list(self.steps)
        top = max((s["rung"] for s in steps), default=0)
        return {"rung": top, "rung_name": RUNGS[top], "degraded": top >= 2, "steps": steps}


_breaker, _breaker_lock = {}, threading.Lock()


def record_oom(stage, now=None):
    now = time.time() if now is None else now
    with _breaker_lock:
        hits = [t for t in _breaker.get(stage, []) if now - t < BREAKER_WINDOW_S] + [now]
        _breaker[stage] = hits
        return len(hits)


def breaker(now=None):
    """{stage: out of memory errors in the last hour} and `fits`: False when one stage reached BREAKER_COUNT (rule 8)."""
    now = time.time() if now is None else now
    with _breaker_lock:
        counts = {s: len([t for t in h if now - t < BREAKER_WINDOW_S]) for s, h in _breaker.items()}
    counts = {s: n for s, n in counts.items() if n}
    return {"oom_last_hour": counts, "fits": not any(n >= BREAKER_COUNT for n in counts.values())}


def climb(stage, primary, label="", smaller=(), cpu=None, journal=None, sleep=time.sleep, wait_s=None, note=print):
    """Run `primary()`; on a NoRoom go down the ladder. `smaller` is a list of (label, fn), `cpu` one (label, fn) or None.
    Returns Outcome(result, rung, rung_name, model). Raises NoRoom (with `report`) when every rung failed; any other
    exception passes through at once."""
    wait_s = RETRY_WAIT_S if wait_s is None else wait_s
    steps = [("first", label, primary), ("retry", label, primary)] + [("smaller", l, f) for l, f in smaller]
    if cpu:
        steps.append(("cpu", cpu[0], cpu[1]))
    tried = []
    for name, lab, fn in steps:
        rung = RUNGS.index(name)
        if name == "retry":
            note(f"ladder {stage}: the GPU ran out of memory, waiting {wait_s:g} s, then {lab or stage} once more")
            sleep(wait_s)
        elif name != "first":
            note(f"ladder {stage}: rung {rung} ({name}): {lab}")
        try:
            result = fn()
        except NoRoom as e:
            record_oom(stage)
            tried.append({"stage": stage, "rung": rung, "rung_name": name, "model": lab, "outcome": "no room", "reason": str(e)[:200]})
            if journal:
                journal.add(tried[-1])
            continue
        if rung and journal:
            journal.add({"stage": stage, "rung": rung, "rung_name": name, "model": lab, "outcome": "ok", "reason": "",
                         "message": log_line(rung)})
        return Outcome(result, rung, name, lab)
    report = {"rung": 4, "rung_name": "wait", "stage": stage, "steps": tried}
    note(f"ladder {stage}: no rung left, the job waits for the GPU (nothing is lost)")
    raise NoRoom(f"{stage}: the GPU is full", stage=stage, report=report)


def log_line(rung):
    """One plain line for the Activity log (Texzel shows the words of plan section 7)."""
    return {2: "The GPU ran out of memory. Texzel used a smaller model for this recording.",
            3: "The GPU ran out of memory. Texzel used the processor. This takes longer.",
            4: "The GPU is full. This recording waits. Nothing is lost."}.get(rung, "")
