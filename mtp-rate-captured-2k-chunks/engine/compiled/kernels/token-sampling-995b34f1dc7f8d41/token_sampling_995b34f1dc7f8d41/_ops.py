import torch

ops = getattr(torch.ops, 'token_sampling_995b34f1dc7f8d41')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"token_sampling_995b34f1dc7f8d41::{op_name}"
