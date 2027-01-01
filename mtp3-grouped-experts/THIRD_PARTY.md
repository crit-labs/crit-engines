# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (attention-state, device-placement, expert-tensors, experts-reference, fused-norms, greedy-head-drafter, grouped-experts, lookup-table-rows, memory-table-rows, model-template, mtp-decode, partitioned-attention, projections-dense, quantized-projections, qwen4-exp-model, recurrent-state-recovery, sequential-recurrence, softmax-attention, token-constraints, token-sampling, topk-router, torch-norms) | `engine/plugins/` (code they import under `engine/plugins/_sources/`), copied unchanged, but for their manifests, from crit's library on main between 0.36.0 and 0.37.0 by `crit plugins add` | Apache-2.0 | Every slot of the engine: the Qwen4-35B-A3B model and its MTP layer, NVFP4 experts on the device, projections, KV pages, attention, recurrence, norms, sampling and drafting |
| crit Core, `crit_plugins` and crit's kernels (grouped-experts, mma-rows, fixed-tile-gemm, fp8-block-rows, fused-norms, paged-kv-attention, sparse-indexer, recurrent-scans, token-sampling, topk-routing and the others the plugins call) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| FlashInfer 0.7.3 | the crit environment (not redistributed); imported only by library-plugin alternatives this configuration does not select | Apache-2.0 | Not used by the engine |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers | the crit environment (not redistributed); used only by the plugins' tests | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| RadixArk/Qwen4-35B-A3B-NVFP4 checkpoint (a quantized derivative of Qwen/Qwen4-35B-A3B), its MTP layer, tokenizer and chat template | read from the user's local model folder (not redistributed) | Apache-2.0 | Weights, draft layer, n-gram table, tokenizer, chat template |

The configuration (`engine/configuration.json`) and the kernel tuning tables (`engine/tuning/`) was made for this engine in crit run `run-20261231T190123Z-af71a31a`. No other inference engine's source, kernels or prepared artifacts were used.
