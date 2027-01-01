# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (attention-state, chain-verifier, device-placement, fused-norms, hidden-state-drafters, lookup-table-rows, memory-table-rows, model-template, muse-glimmer-model, projections-dense, quantized-projections, softmax-attention, token-constraints, token-sampling, torch-norms) | `engine/plugins/` (code they import under `engine/plugins/_sources/`), copied unchanged, but for their manifests, from crit's library on main between 0.36.0 and 0.37.0 by `crit plugins add` | Apache-2.0 | Every slot of the engine: the Muse Glimmer model, the DFlash 2 companion drafter as the draft head, projections on the stored NVFP4 weights, KV pages, attention, norms, sampling, drafting and verification |
| crit Core, `crit_plugins` and crit's kernels (mma-rows, int-block-experts, fused-norms, paged-kv-attention, row-ops, token-sampling and the others the plugins call) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| FlashInfer 0.7.3 | the crit environment (not redistributed); imported only by library-plugin alternatives this configuration does not select | Apache-2.0 | Not used by the engine |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers | the crit environment (not redistributed); used only by the plugins' tests | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| meta-models/Muse-Glimmer-1.5-30B-NVFP4 checkpoint, tokenizer and chat template | read from the user's local model folder (not redistributed) | Apache-2.0 | Weights, tokenizer, chat template |
| meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (the checkpoint's DFlash 2 companion drafter) | a drafter download crit pull fetches (not redistributed) | Apache-2.0 | The draft head |

The configuration (`engine/configuration.json`) and the kernel tuning tables (`engine/tuning/`) was made for this engine in crit run `run-20261231T152725Z-ee2d9cf4`. No other inference engine's source, kernels or prepared artifacts were used.
