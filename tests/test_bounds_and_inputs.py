"""Bounds that can only err wide, a reason for every missing bound, and a fit's
inputs read the way the fitter read them."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tcat_profile import cli, walk as pf
from tcat_profile.inputs import (ABSENT_SEED, ANCHOR, PARENT_SEED, FitInputsError,
                                 classify_fit_inputs)
from tcat_tool.sdk.contract import ToolError
from tcat_tool.sdk.store.local import LocalStore

C = 0.09   # the walked constant's weight: its profile is 1 + C^2 a^2 exactly


def _noise():
    """A long residual block with sum of squares 1, so n_eff is large and the
    F-form threshold sits close to 1."""
    noise = np.random.default_rng(0).normal(size=2000)
    return noise / np.sqrt(noise @ noise)


def _exact_upper(result):
    return float(np.sqrt(result.threshold_ratio - 1.0) / C)


def test_bisection_reoptimises_from_the_walks_own_starts():
    """For each pin of `a` the free `b` has two basins: a good one at b = -a that the
    walk tracks from its previous point, and a worse one at b = 0.3 that a start at
    the optimum (b = 0) falls into once a >= 0.3. Bisection started from the optimum
    alone read the worse basin as "above threshold" and moved the bound inward by
    nearly a tenth of a decade; started from the bracket ends' vectors it finds the
    true crossing."""
    noise = _noise()

    def residual(v):
        a, b = v
        return np.r_[noise, C * a, 3.0 * (b + a) * (b - 0.3), 0.1 * (b + a)]

    result = pf.profile(residual, np.array([0.0, 0.0]), np.array([[-3, 3], [-3, 3]]),
                        ("a", "b"), channel_residuals=lambda v: [residual(v)], only=["a"],
                        step_decades=0.2, refine_decades=0.005, max_steps=10)
    assert result.ended_because["a"]["upper"] == pf.CROSSED
    assert abs(result.upper[0] - _exact_upper(result)) <= 0.005


def test_an_unintegrable_bisection_point_widens_the_bound_never_narrows_it():
    """A point where every start fails is not 'above the threshold'. Treated as one,
    it moved the bound inward past the true crossing; now bisection stops and the
    bound is the bracket's outer edge, and the side says so."""
    noise = _noise()

    def residual(v):
        a, b = v
        if 0.45 < a < 0.55:
            return np.full(len(noise) + 2, np.nan)
        return np.r_[noise, C * a, b]

    result = pf.profile(residual, np.array([0.0, 0.0]), np.array([[-3, 3], [-3, 3]]),
                        ("a", "b"), channel_residuals=lambda v: [residual(v)], only=["a"],
                        step_decades=0.2, refine_decades=0.005, max_steps=10)
    assert result.upper[0] >= _exact_upper(result)
    assert result.upper[0] == pytest.approx(0.6)
    assert result.ended_because["a"]["upper"] == pf.CROSSED_AT_BRACKET_EDGE


def test_every_missing_bound_carries_the_reason_the_walk_ended():
    """Four causes of "no bound", told apart: a walk that ran its budget below the
    threshold, one that reached the box, one that could not integrate the next pin,
    and the crossing that did happen."""
    noise = _noise()

    def residual(v):
        a, flat, boxed, fragile = v
        if abs(fragile) > 0.3:
            return np.full(len(noise) + 1, np.nan)
        return np.r_[noise, C * a]

    bounds = np.array([[-3, 3], [-3, 3], [-0.5, 0.5], [-3, 3]], float)
    result = pf.profile(residual, np.zeros(4), bounds, ("a", "flat", "boxed", "fragile"),
                        channel_residuals=lambda v: [residual(v)], step_decades=0.2,
                        refine_decades=0.01, max_steps=3)
    assert result.ended_because == {
        "a": {"lower": pf.CROSSED, "upper": pf.CROSSED},
        "flat": {"lower": pf.NO_CROSSING, "upper": pf.NO_CROSSING},
        "boxed": {"lower": pf.LEFT_THE_BOX, "upper": pf.LEFT_THE_BOX},
        "fragile": {"lower": pf.UNINTEGRABLE, "upper": pf.UNINTEGRABLE},
    }
    assert result.as_dict()["ended_because"] == result.ended_because


def test_the_reference_rss_is_the_exactly_rounded_sum(monkeypatch):
    """Every ratio is formed against the reference, so it goes through the same
    alignment-independent reduction as every re-optimisation, not `r @ r`."""
    from tcat_fit import parallel

    seen = []
    real = parallel.sum_of_squares
    monkeypatch.setattr(parallel, "sum_of_squares",
                        lambda r: seen.append(np.asarray(r).copy()) or real(r))
    noise = _noise()

    def residual(v):
        return np.r_[noise, C * v[0]]

    pf.profile(residual, np.zeros(1), np.array([[-3.0, 3.0]]), ("a",),
               channel_residuals=lambda v: [residual(v)], max_steps=2)
    assert any(np.array_equal(r, residual(np.zeros(1))) for r in seen)


def test_the_state_names_why_a_side_has_no_bound(tmp_path, monkeypatch):
    from test_cli_refusals import _ctx, _patched

    report, _ = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5)
    names = ("k1", "k2", "log10_scale")
    result = pf.ProfileResult(
        names=names, k_hat=np.array([1.0, 2.0, -2.0]), rss_reference=1e-5,
        threshold_ratio=1.02, n_eff=100.0, lower=[0.8, None, None], upper=[None, None, None],
        points={n: [] for n in names}, best_point=np.array([1.0, 2.0, -2.0]),
        ended_because={"k1": {"lower": pf.CROSSED, "upper": pf.LEFT_THE_BOX},
                       "k2": {"lower": pf.UNINTEGRABLE, "upper": pf.NO_CROSSING}})
    monkeypatch.setattr(cli.walk_mod, "profile", lambda *a, **k: result)
    monkeypatch.setattr(cli.kdata, "constant_bounds", lambda m: [[-8.0, 13.0], [-8.0, 13.0]])
    ctx = _ctx(tmp_path, report, {"constants": "k1,k2"})
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    cli._profile(ctx)
    written = json.loads((ctx.workdir / "profile-report.json").read_text())
    assert written["states"] == {"k1": "one-sided (upper: left-the-box)",
                                 "k2": "no crossing (lower: unintegrable, upper: no-crossing)"}
    assert written["ended_because"]["k1"]["upper"] == pf.LEFT_THE_BOX
    ensemble = json.loads((ctx.workdir / "ensemble.json").read_text())
    assert ensemble["identifiability"]["ended_because"] == written["ended_because"]
    assert ensemble["identifiability"]["unidentifiable"] == ["k1", "k2"]


# -------------------------------------------------------------- a fit's inputs


def _commit(store, artifact_id, files):
    work = store.root / ".t" / artifact_id
    work.mkdir(parents=True)
    for name, text in files.items():
        (work / name).write_text(text, encoding="utf-8")
    (work / "provenance.json").write_text(json.dumps({"artifact_id": artifact_id}),
                                          encoding="utf-8")
    store.put(work, artifact_id, durability="ephemeral")


SPEC = "spec-toy-2026-01-01-000001"
DATA = "conc-toy-run-2026-01-01-000002"
PARENT = "red-toy-rung-2026-01-01-000003"
ANCHOR_FIT = "fit-toy-2026-01-01-000004"
ABSENT_FIT = "fit-toy-2026-01-01-000005"


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path / "store")
    _commit(s, SPEC, {"model-spec.json": "{}"})
    _commit(s, DATA, {"dataset.json": json.dumps({"dataset_id": "toy"}),
                      "toy.csv": "time_s,co2_frac\n0,0\n"})
    _commit(s, PARENT, {"reduce-report.json": "{}", "parent-seed.json": "{}"})
    _commit(s, ANCHOR_FIT, {"report.json": "{}"})
    return s


def test_a_fits_inputs_are_sorted_into_data_and_seeds(store):
    record = {"inputs": [SPEC, DATA, PARENT, ANCHOR_FIT, ABSENT_FIT]}
    sorted_inputs = classify_fit_inputs(store, record)
    assert sorted_inputs.spec == SPEC
    assert sorted_inputs.data == (DATA,)
    assert sorted_inputs.seeds == ((PARENT, PARENT_SEED), (ANCHOR_FIT, ANCHOR),
                                   (ABSENT_FIT, ABSENT_SEED))


def test_absent_data_is_refused_by_name(store):
    with pytest.raises(FitInputsError, match="conc-gone-2026-01-01-000009.*data"):
        classify_fit_inputs(store, {"inputs": [SPEC, "conc-gone-2026-01-01-000009"]})


def test_a_fit_seeded_from_a_parent_seed_or_an_absent_anchor_is_rebuilt(store, monkeypatch):
    """A refit seeded by a reduction rung's `parent-seed.json` (no dataset.json, no
    report.json) used to fall through to reading the seed as a dataset -- a
    FileNotFoundError traceback -- and an absent anchor to a KeyError."""
    built = []
    monkeypatch.setattr(cli.kdata, "run_from", lambda mech, doc, table, dt: built.append(doc) or doc)
    record = {"inputs": [SPEC, PARENT, DATA, ABSENT_FIT], "parameters": {}}
    runs, _settings = cli._rebuild_runs(store, record, mech=None)
    assert runs == [{"dataset_id": "toy"}]


def test_missing_data_is_a_tool_error_not_a_traceback(store):
    with pytest.raises(ToolError, match="not in this store"):
        cli._rebuild_runs(store, {"inputs": [SPEC, "conc-gone-2026-01-01-000009"],
                                  "parameters": {}}, mech=None)


# ----------------------------------------------------------------- parameters


@pytest.mark.parametrize("param", ["restarts=2", "window=10", "anything=1"])
def test_an_unknown_param_is_refused_not_hashed_and_ignored(param):
    args = cli.PROFILE.build_parser().parse_args(
        ["--in", "fit-x-2026-01-01-abcdef", "--dry-run", "--param", param])
    with pytest.raises(ToolError, match="unknown parameter"):
        cli.PROFILE.plan(args)


def test_a_flag_and_a_param_that_disagree_are_refused():
    args = cli.PROFILE.build_parser().parse_args(
        ["--in", "fit-x-2026-01-01-abcdef", "--dry-run", "--level", "0.9",
         "--param", "level=0.8"])
    with pytest.raises(ToolError, match="level"):
        cli.PROFILE.plan(args)


def test_restarts_is_no_longer_a_flag():
    with pytest.raises(SystemExit):
        cli.PROFILE.build_parser().parse_args(
            ["--in", "fit-x-2026-01-01-abcdef", "--restarts", "2"])


def test_the_threshold_is_not_re_exported_from_the_walk():
    """Callers import it from tcat_fit.threshold, where it lives."""
    assert not hasattr(pf, "integrated_autocorrelation")
