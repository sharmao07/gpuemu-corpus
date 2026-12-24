"""Stable last-axis log-softmax with float32 accumulation."""

import numpy as np


def run(inputs):
    x = inputs["input"]
    logits = x.astype(np.float32)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_sum = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return (shifted - log_sum).astype(x.dtype)
