import torch

ops = getattr(torch.ops, 'topk_routing_524c6c67e6106331')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"topk_routing_524c6c67e6106331::{op_name}"
