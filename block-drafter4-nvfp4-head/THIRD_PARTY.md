# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (attention-state, device-placement, expert-tensors, experts-reference, fused-norms, greedy-head-drafter, grouped-experts, inkling2-loop-model, lookup-table-rows, memory-table-rows, model-template, projections-dense, quantized-projections, sequential-recurrence, softmax-attention, token-constraints, token-sampling, topk-router, torch-norms) | `engine/plugins/` (code they import under `engine/plugins/_sources/`), copied unchanged, but for their manifests, from crit's library on main between 0.36.0 and 0.37.0 by `crit plugins add` | Apache-2.0 | Every slot of the engine: the looped Inkling-2 model, projections and experts on the stored weights, routing, KV pages, attention, convolutions, norms, sampling and the block drafter |
| crit Core, `crit_plugins` and crit's kernels (grouped-experts, mma-rows, fp8-block-rows, row-ops, block-attention, recurrent-scans, fused-norms, paged-kv-attention, token-sampling and the others the plugins call) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| FlashInfer 0.7.3 | the crit environment (not redistributed); imported only by library-plugin alternatives this configuration does not select | Apache-2.0 | Not used by the engine |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers | the crit environment (not redistributed); used only by the plugins' tests | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| thinkingmachines/Inkling-2-Mini checkpoint, its MTP block drafter (`mtp.safetensors`), tokenizer and chat template | read from the user's local model folder (not redistributed) | Apache-2.0 | Weights, block drafter, tokenizer, chat template |

The configuration (`engine/configuration.json`) and the kernel tuning tables (`engine/tuning/`) was made for this engine in crit run `run-20261231T004740Z-9182493b`. No other inference engine's source, kernels or prepared artifacts were used.
