import torch

ops = getattr(torch.ops, 'mma_rows_59f45aa340b68501')


def add_op_namespace_prefix(op_name: str) -> str:
    return f"mma_rows_59f45aa340b68501::{op_name}"
