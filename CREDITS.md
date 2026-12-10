# Credits

## Code

The router is original work of this project. It uses these packages at run time: numpy (BSD-3-Clause), PyAV (BSD-3-Clause) and texzel-trl (Apache-2.0). The optional text language ID uses fastText (MIT).

## Test data

* `tests/recorded/fleurs-ta-1662.*` are model replies (word times and the top CTC pieces) for one Tamil clip of the FLEURS corpus (Google, CC BY 4.0, https://huggingface.co/datasets/google/fleurs). The audio is not included. Only the replies are.
* `tests/recorded/jfk.parakeet.json` is the text and word pieces a Parakeet service gave for a short clip of a public speech of John F. Kennedy (public domain). The model that made the replies is NVIDIA Parakeet TDT 0.6B v2, licensed under CC BY 4.0 (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2).

## Models the router can route to

None is shipped. You download and run them yourself, and each has its own licence. Check it before you use a model.

| Role | Model that was tested | Licence |
|---|---|---|
| Any language (the first look at every chunk) | omniASR CTC (Meta) | Apache-2.0 |
| English and Arabic (second look) | Cohere Transcribe 2.0 | Apache-2.0 |
| English on a processor only | NVIDIA Parakeet TDT 0.6B v2 (int8, sherpa-onnx) | CC BY 4.0, credit required |
| Text language ID | fastText `lid.176.ftz` | CC BY-SA 3.0 |
| Speech regions | Silero VAD | MIT |
| Speaker turns | pyannote community-1 | see the model page |
| Translation | Gemma (Google) | the Gemma terms |
| Optional word aligner | Meta MMS_FA | CC BY-NC 4.0, non-commercial use only |

The router never downloads a model. It calls them by name through llama-swap.
