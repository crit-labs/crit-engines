import torch

ops = getattr(torch.ops, 'decode_gemv_4cbc1b6f78b552be')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"decode_gemv_4cbc1b6f78b552be::{op_name}"
