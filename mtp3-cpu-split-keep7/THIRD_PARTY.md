# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (attention-state, device-placement, expert-offload, expert-tensors, experts-reference, fused-norms, greedy-head-drafter, lookup-table-rows, memory-table-rows, model-template, mtp-decode, nemotron-h-model, partitioned-attention, projections-dense, quantized-projections, sequential-recurrence, softmax-attention, token-constraints, token-sampling, topk-router, torch-norms) | `engine/plugins/` (code they import under `engine/plugins/_sources/`), copied unchanged, but for their manifests, from crit's library after 0.37.0 by `crit plugins add` | Apache-2.0 | Every slot of the engine: the Nemotron-H model (Mamba-2, latent mixture of experts, attention without positions) and its MTP layer, routed experts in host memory behind a device cache with misses split between the CPU and the link, projections, KV pages, attention, recurrence, norms, sampling and drafting |
| crit Core, `crit_plugins` and crit's kernels (the ones the plugins call) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers 5.20.2 | the crit environment (not redistributed) | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 checkpoint, its MTP layer, tokenizer and chat template | read from the user's local model folder (not redistributed) | OpenMDW-1.1 | Weights, draft layer, tokenizer, chat template (the text path; the vision tower is not loaded) |

The configuration (`engine/configuration.json`) was made for this engine in crit run `run-20270102T033048Z-57c63f34`. The changes to crit's library this engine needed were written in the same run and are crit's own code. No other inference engine's source, kernels or prepared artifacts were used.
