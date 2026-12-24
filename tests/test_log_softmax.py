"""The seeded log-of-softmax bug needs a wider gap than uniform [-10, 10]."""

from pathlib import Path
import sys

import numpy as np
import pytest

from gpuemu_corpus import corpus_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "drivers"))
import _p1lib as lib  # noqa: E402


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_log_softmax_underflow(dtype):
    control, buggy = lib.load_corpus(corpus_dir(), ["log_softmax", "log_softmax_llm_buggy"])
    assert control.ref_script == buggy.ref_script
    assert control.meta["notes"] and buggy.meta["notes"]
    # The second row also checks last-axis normalization after a large shift.
    inputs = {"input": np.array([[[0, -200], [10000, 10000]]], dtype=dtype)}
    expected = lib.run_reference(control.ref_script, inputs)
    np.testing.assert_array_equal(expected, np.array([[[0, -200], [-np.log(2)] * 2]], dtype=dtype))
    stable = control.run(inputs)
    assert stable.dtype == expected.dtype
    assert lib.compare(stable, expected, control.tol(dtype))["passed"]
    broken = buggy.run(inputs)
    assert np.isneginf(broken[0, 0, 1])
    result = lib.compare(broken, expected, buggy.tol(dtype))
    assert result["failure_kind"] == "inf"
    assert result["error_stats"]["num_exceeding"] == 1
