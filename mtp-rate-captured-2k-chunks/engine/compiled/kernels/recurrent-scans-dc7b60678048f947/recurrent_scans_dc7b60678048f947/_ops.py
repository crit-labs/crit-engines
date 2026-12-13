import torch

ops = getattr(torch.ops, 'recurrent_scans_dc7b60678048f947')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"recurrent_scans_dc7b60678048f947::{op_name}"
