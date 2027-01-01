# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (qwen3-5-model and the models core model-template with its techniques, quantized-projections, projections-dense, attention-state, softmax-attention, sequential-recurrence, fused-norms, torch-norms, token-constraints, token-sampling, greedy-head-drafter, chain-verifier, lookup-table-rows, memory-table-rows, device-placement, experts-reference, expert-tensors, topk-router) | `engine/plugins/CATEGORY/ID` (code they import under `engine/plugins/_sources/`), copied from crit's library by `crit plugins add`; attention-state from a later commit than the rest, with the FP8 prompt reader for 256-wide heads | Apache-2.0 | Every slot of the engine: the Qwen3.5-architecture model and its DFlash 2 draft head, projections on the stored and the re-encoded weights, KV pages, attention, recurrence, norms, sampling, drafting and verification |
| crit Core, `crit_plugins` and crit's kernels | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers | the crit environment (not redistributed); used only by the plugins' tests | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| unsloth/Qwen3.8-27B-NVFP4 checkpoint, tokenizer and chat template | read from the user's local model folder (not redistributed) | Apache-2.0 | Weights, tokenizer, chat template |
| incoai/Qwen3.8-27B-DFlash2 (a DFlash 2 drafter for Qwen3.8-27B) | a drafter download crit pull fetches (not redistributed) | Apache-2.0 | The draft head |

Every plugin is a copy of crit's library; the configuration (`engine/configuration.json`), its decisions record and the kernel tuning tables (`engine/tuning/`) were made for this engine in crit run `run-20261228T023431Z-6657bb1f`. No other inference engine's source, kernels or prepared artifacts were used.
