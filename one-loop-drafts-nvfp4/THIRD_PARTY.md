# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (dory2-model from crit's finished model plugins and the models core model-template with its techniques, quantized-projections, projections-dense, partitioned-attention, softmax-attention, attention-state, householder-recurrence, sequential-recurrence, fused-norms, torch-norms, token-constraints, token-sampling, greedy-head-drafter, chain-verifier, mtp-decode, lookup-table-rows, memory-table-rows, device-placement, checkpoint-storage) | `engine/plugins/CATEGORY/ID` (code they import under `engine/plugins/_sources/`), copied from crit's library at the run's commit by `crit plugins add` | Apache-2.0 | Every slot of the engine: the Dory 2.0 model and its self-drafting, projections, KV pages, attention, recurrences, norms, sampling, drafting and verification |
| vLLM's Dory 2.0 implementation (vllm-project/vllm pull request 69214, `vllm/model_executor/models/dory2.py`) | ported to plain PyTorch in `engine/plugins/dory2-model/tests/reference/modeling_dory2.py`; the engine does not run it | Apache-2.0 | The reference the model plugin's tests compare against, and crit Eval's reference scores |
| crit Core, `crit_plugins` and crit's kernels (mma-rows, int-block-experts, fixed-tile-gemm, fp8-block-rows, decode-gemv, recurrent-scans, fused-norms, paged-kv-attention, token-sampling) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers 5.27.1 | the crit environment (not redistributed); used only by the plugins' tests and crit Eval's reference | Apache-2.0 | Runs the reference implementation |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 checkpoint, tokenizer and chat template | read from the user's local model folder (not redistributed) | OpenMDW-1.1 | Weights, tokenizer, chat template |

`engine/plugins/` is crit's library at the run's commit, unchanged. The Dory 2.0 model plugin and the library changes it
needed were written in the same run and committed to crit itself with their tests. The configuration
(`engine/configuration.json`), its decisions record and its kernel record were made for this engine in that run.
