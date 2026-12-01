# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (nemotron-h-model and the models core model-template with its techniques, expert-offload, host-expert-tier, host-expert-arithmetic, grouped-experts, device-expert-cache, expert-streamed-prefill, expert-tensors, experts-reference, topk-router, quantized-projections, projections-dense, partitioned-attention, softmax-attention, attention-state, sequential-recurrence, recurrent-state-recovery, fused-norms, torch-norms, token-constraints, token-sampling, greedy-head-drafter, chain-verifier, mtp-decode, lookup-table-rows, memory-table-rows, checkpoint-storage, device-placement) | `engine/plugins/CATEGORY/ID` (code they import under `engine/plugins/_sources/`), copied from crit's library at the run's commit by `crit plugins add` | Apache-2.0 | Every slot of the engine: the Nemotron-H model (Mamba-2, latent mixture of experts, attention without positions), routed experts in host memory behind an elastic device cache with a CPU tier for misses, projections on the stored weights, KV pages, attention, recurrence, norms and sampling |
| crit Core, `crit_plugins` and crit's kernels (grouped-experts, recurrent-scans, mma-rows, fused-norms, paged-kv-attention, token-sampling, topk-routing and the others the plugins call) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers 5.20.2 | the crit environment (not redistributed); used only by the plugins' tests | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 checkpoint, tokenizer and chat template | read from the user's local model folder (not redistributed) | OpenMDW-1.1 | Weights, tokenizer, chat template (the text path; the vision tower is not loaded) |

The library pieces this engine needed were written in its crit run `run-20261129T212426Z-67024900` and are crit's own
code, each with its tests: the nemotron-h-model plugin, the Mamba-2 linear rule of recurrent-scans and
recurrent-state-recovery, ungated relu² experts in grouped-experts, expert-offload and the CPU tier, and the
model-template's single-block hybrid layers. The plugin copies in `engine/plugins/` are crit's library at that commit,
unchanged. The configuration (`engine/configuration.json`) was made for this engine in the same run. No other
inference engine's source, kernels or prepared artifacts were used.
