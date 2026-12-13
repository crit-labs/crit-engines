import torch

ops = getattr(torch.ops, 'fp8_block_rows_13b11f55bc81ed32')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"fp8_block_rows_13b11f55bc81ed32::{op_name}"
