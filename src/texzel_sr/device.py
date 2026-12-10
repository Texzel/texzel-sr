"""Where Parakeet runs: `cpu` (llama-swap model `parakeet`), `gpu` (model `parakeet-gpu`, behind gpu-guard, ASR stage group) or `auto`.

The setting is PARAKEET_DEVICE (env, default `auto`). A request can carry `device=auto|cpu|gpu`, which wins over the env value.
`auto` takes the GPU only when the card has room (free VRAM at least PARAKEET_GPU_MB, read with nvidia-smi, keep it equal to the
budget of the GPU model's own launcher) and no plugin idle check reports the card busy (see plugins.py); with no NVIDIA card, no nvidia-smi or a recent GPU failure it
takes the CPU. `gpu` is taken as asked. A GPU model that fails is retried on the CPU by the router (see router.en_call), and
`auto` keeps off the GPU for FAIL_COOLDOWN_S after that.

HOOK for other backends: onnxruntime has no Vulkan provider. AMD (ROCm, MIGraphX) and Intel/Windows (OpenVINO, DirectML) would be
new llama-swap entries (for example `parakeet-rocm`) that run the Parakeet service with its provider set to that one. Add the
device name to DEVICES, the model to GPU_MODELS and the free memory probe to FREE_PROBES. Nothing else in the router changes.
Standard library only.
"""

import os
import subprocess
import time

from . import align, plugins

DEVICES = ("auto", "cpu", "gpu")
CPU_MODEL = align.PARAKEET_MODEL
GPU_MODEL = os.environ.get("PARAKEET_GPU_MODEL", "parakeet-gpu")
GPU_MODELS = {"gpu": GPU_MODEL}   # device name -> llama-swap model (hook: add "rocm", "openvino" ... here)
GPU_NEED_MB = int(os.environ.get("PARAKEET_GPU_MB", "1500"))   # keep equal to the number in the parakeet-gpu llama-swap entry
FAIL_COOLDOWN_S = 60.0
FREE_CACHE_S = 5.0
DEFAULT = os.environ.get("PARAKEET_DEVICE", "auto").strip().lower()
if DEFAULT not in DEVICES:
    raise SystemExit(f"PARAKEET_DEVICE must be one of {', '.join(DEVICES)}, not {DEFAULT!r}")


class BadDevice(ValueError):
    """The device value is not usable (400)."""


_free = [0.0, None]   # [when read, free MB or None]
_failed = [0.0]       # when the GPU model last failed


def nvidia_free_mb():
    """Free VRAM in MB of the first NVIDIA card, None when there is no card or no nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        return int(out.stdout.splitlines()[0].strip()) if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


FREE_PROBES = {"gpu": nvidia_free_mb}   # device name -> function giving free MB or None (hook for other cards)


def free_mb(device="gpu"):
    now = time.time()
    if now - _free[0] > FREE_CACHE_S:
        _free[:] = [now, FREE_PROBES[device]()]
    return _free[1]


def render_busy():
    """A reason when another program holds the card, from the idle checks of the plugins, else None. With no plugin it is always None."""
    return plugins.busy_reason(align.SWAP)


def requested(fields):
    """The `device` field of a request: None when absent or empty. Raises BadDevice for anything but auto, cpu or gpu."""
    raw = (dict(fields).get("device") or "").strip().lower()
    if raw and raw not in DEVICES:
        raise BadDevice(f"device must be one of {', '.join(DEVICES)}, not {raw!r}")
    return raw or None


def pick(asked=None, default=None):
    """(llama-swap model, reason) for one request. The request value wins over PARAKEET_DEVICE."""
    want = asked or default or DEFAULT
    if want == "cpu":
        return CPU_MODEL, "device=cpu"
    if want == "gpu":
        return GPU_MODEL, "device=gpu"
    if time.time() - _failed[0] < FAIL_COOLDOWN_S:
        return CPU_MODEL, "auto: the GPU failed a moment ago"
    busy = render_busy()
    if busy:
        return CPU_MODEL, f"auto: {busy}"
    free = free_mb()
    if free is None:
        return CPU_MODEL, "auto: no NVIDIA card"
    if free < GPU_NEED_MB:
        return CPU_MODEL, f"auto: only {free} MB free, need {GPU_NEED_MB}"
    return GPU_MODEL, f"auto: {free} MB free"


def note_failure():
    _failed[0] = time.time()


def supported():
    """Devices each model can run on, for the Settings dropdown. `auto` is always allowed for a model that lists more than one."""
    return {CPU_MODEL: ["cpu", "gpu"], os.environ.get("OTHER_MODEL", "omniasr"): ["gpu"], os.environ.get("EN_MODEL") or "cohere": ["gpu"]}


def info():
    return {"default": DEFAULT, "choices": list(DEVICES), "models": {"cpu": CPU_MODEL, **GPU_MODELS}, "gpu_need_mb": GPU_NEED_MB,
            "supported": supported()}
