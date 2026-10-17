"""The walk's chains and crossings run concurrently and give the serial answer.

`walk.profile(setup=...)` (2026-10-12) runs each (constant, direction) chain and
each crossing bisection in a worker (`tcat_fit.parallel`), replayed in the
serial order. The worker count is not hashed, so it must change nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcat_profile import walk as pf

pytest.importorskip("tcat_fit")


def _data(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(60, 3))
    b = A @ np.array([0.5, -0.3, 1.2]) + 0.05 * rng.normal(size=60)
    return A, b


def _linear_setup(seed):
    """Picklable by reference: a worker rebuilds the closures from the seed."""
    A, b = _data(seed)

    def residual(v):
        return A @ np.asarray(v) - b

    return residual, None, None


def _walk(setup):
    A, b = _data(3)
    x_hat = np.linalg.lstsq(A, b, rcond=None)[0]
    residual, _jac, _adm = _linear_setup(3)
    lines = []
    result = pf.profile(residual, x_hat, np.array([[-10.0, 10.0]] * 3), ("a", "b", "c"),
                        channel_residuals=lambda v: [residual(v)], step_decades=0.2,
                        refine_decades=0.02, max_nfev=200, log=lines.append,
                        setup=setup, setup_args=(3,) if setup else ())
    return result, lines


def test_a_parallel_walk_is_the_serial_walk(monkeypatch):
    serial, serial_lines = _walk(None)
    monkeypatch.setenv("TCAT_WORKERS", "3")
    pooled, pooled_lines = _walk(_linear_setup)
    assert serial.lower == pooled.lower and serial.upper == pooled.upper
    assert serial.points == pooled.points
    assert serial.rss_reference == pooled.rss_reference
    assert np.asarray(serial.best_point).tobytes() == np.asarray(pooled.best_point).tobytes()
    assert serial_lines == pooled_lines                  # progress replayed in serial order
    assert all(v is not None for v in serial.lower + serial.upper)


def test_one_worker_with_a_setup_is_still_the_serial_walk(monkeypatch):
    serial, _ = _walk(None)
    monkeypatch.setenv("TCAT_WORKERS", "1")
    one, _ = _walk(_linear_setup)
    assert serial.lower == one.lower and serial.upper == one.upper and serial.points == one.points
