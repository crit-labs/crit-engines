import torch

ops = getattr(torch.ops, 'grouped_experts_dc6b77c3eaa5d552')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"grouped_experts_dc6b77c3eaa5d552::{op_name}"
