"""Seeded bug: a tiny probability can round to zero before taking its log."""

import numpy as np


def run(inputs):
    x = inputs["input"]
    logits = x.astype(np.float32)
    with np.errstate(under="ignore", divide="ignore"):
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities = weights / weights.sum(axis=-1, keepdims=True)
        return np.log(probabilities).astype(x.dtype)
