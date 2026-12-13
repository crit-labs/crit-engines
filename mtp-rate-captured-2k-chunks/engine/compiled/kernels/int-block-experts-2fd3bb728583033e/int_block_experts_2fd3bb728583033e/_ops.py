import torch

ops = getattr(torch.ops, 'int_block_experts_2fd3bb728583033e')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"int_block_experts_2fd3bb728583033e::{op_name}"
