"""texzel-sr: a speech router, an OpenAI style speech API in front of llama-swap.

Start it with `python -m texzel_sr --port 8099`. The modules are `router` (the HTTP server and the chunk route),
`longform` (long recordings, translation, speaker turns, health), `align` (word times), `ladder` (out of memory steps),
`device` (CPU or GPU for Parakeet), `gpuchunks` and `plugins` (hooks for one site).
"""

__version__ = "0.2.0"
API_VERSION = 2   # the `version` field of GET /health
