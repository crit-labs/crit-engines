# Third-party components

| Component | Where | License | Use |
| --- | --- | --- | --- |
| crit library plugins (qwen4-moe-model and the models core model-template with its techniques, grouped-experts, expert-tensors, expert-offload, experts-reference, topk-router, quantized-projections, projections-dense, partitioned-attention, softmax-attention, attention-state, sequential-recurrence, recurrent-state-recovery, fused-norms, torch-norms, token-constraints, token-sampling, greedy-head-drafter, chain-verifier, mtp-decode, draft-trees, hidden-state-drafters, lookup-table-rows, memory-table-rows, device-placement) | `engine/plugins/CATEGORY/ID` (code they import under `engine/plugins/_sources/`), copied from crit's library at the run's commit by `crit plugins add` | Apache-2.0 | Every slot of the engine: the Qwen4-MoE model (gated delta-rule layers, gated block-sparse attention, hyper-connection residual streams, mixture of experts, the MTP layer as the draft head), NVFP4 experts, projections on the stored and FP8 weights, KV pages, attention, recurrence, norms, sampling, drafting and verification |
| crit Core, `crit_plugins` and crit's kernels (grouped-experts, mma-rows, fused-norms, paged-kv-attention, sparse-indexer, recurrent-scans, token-sampling, topk-routing and the others the plugins call) | from the crit checkout (not included); the kernels compile at load | Apache-2.0 | Core's runtime, captured rounds, plugin loader, serving and Eval adapters; the GPU kernels the plugins call |
| FlashInfer 0.7.3 | the crit environment (not redistributed); imported only by library-plugin alternatives this configuration does not select | Apache-2.0 | Not used by the engine |
| PyTorch 2.14.1 (cu130), Triton 3.8.0, safetensors 0.8.0 | the crit environment (not redistributed) | BSD-3-Clause, MIT, Apache-2.0 | Tensors, CUDA graphs, Triton kernels, reading the checkpoint |
| transformers 5.27.0 | the crit environment (not redistributed); used only by the plugins' tests | Apache-2.0 | The reference the model plugin's tests compare against |
| NVIDIA CUDA runtime and toolkit 13.1 | not redistributed | NVIDIA CUDA Toolkit EULA | Kernel builds and launches, CUDA graphs |
| RadixArk/Qwen4-35B-A3B-NVFP4 checkpoint (a quantized derivative of Qwen/Qwen4-35B-A3B), tokenizer and chat template | read from the user's local model folder (not redistributed) | Apache-2.0 | Weights, bundled MTP layer, tokenizer, chat template |

Three changes to the library copies were written for this engine in its crit run `run-20261208T234613Z-56a38278`, each
crit's own code with its tests: the MoE technique re-encodes the MTP layer's 16-bit expert stacks to the slot's format
(`engine/plugins/_sources/models/techniques/ffn/moe/`); model-template's captured prompt chunks return the residual
streams beside the head rows, so a model whose MTP layer reads residual streams captures its prompt chunks
(`chunk_streams`); token-constraints gains a `draw` option (`inverse` or `race`), left at `inverse` here. The rest of
`engine/plugins/` is crit's library at the run's commit, unchanged. The configuration (`engine/configuration.json`) was
made for this engine in the same run. No other inference engine's source, kernels or prepared artifacts were used.
