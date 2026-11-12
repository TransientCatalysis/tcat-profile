"""Each refusal GATES: the walk never starts on an objective it cannot vouch for."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tcat_profile import cli
from tcat_tool.sdk.contract import ToolError


def _ctx(tmp_path, report, parameters=None):
    fit = tmp_path / "fit"
    fit.mkdir()
    (fit / "report.json").write_text(json.dumps(report))
    work = tmp_path / "work"
    work.mkdir()
    return SimpleNamespace(inputs=["fit-x-2026-01-01-abcdef"], input_path=lambda i: fit,
                           parameters=dict(parameters or {}), store=None, workdir=work,
                           log=lambda *_: None)


def test_a_joint_fit_is_refused_by_name(tmp_path):
    ctx = _ctx(tmp_path, {"parameters": ["dH_CO*"], "theta": [0.0]})
    with pytest.raises(ToolError, match="joint"):
        cli._profile(ctx)


def test_an_input_that_is_not_a_fit_is_refused(tmp_path):
    ctx = _ctx(tmp_path, {})
    (tmp_path / "fit" / "report.json").unlink()
    with pytest.raises(ToolError, match="not a fit artifact"):
        cli._profile(ctx)


def _patched(monkeypatch, *, reported_rss, rss, n_runs=1):
    """Everything below the rebuild replaced, so the gates are what is tested."""
    entry = {"label": "run-a", "temperature_K": 459.15, "constants": ["k1", "k2"],
             "log10_k": [1.0, 2.0], "log10_scale": -2.0, "pinned": {},
             "objective_sum_of_squares": reported_rss}
    report = {"runs": [dict(entry, label=f"run-{c}") for c in "ab"[:n_runs]]}
    monkeypatch.setattr(cli, "read_record", lambda d: {"inputs": ["spec-x", "conc-x"], "parameters": {}})
    monkeypatch.setattr(cli, "_read_spec", lambda d: {})
    monkeypatch.setattr(cli.mech_mod, "from_document", lambda d: SimpleNamespace())
    monkeypatch.setattr(cli.mech_mod, "spec_reactor", lambda m: None)
    run = SimpleNamespace(temperature_K=459.15)
    monkeypatch.setattr(cli, "_rebuild_runs", lambda s, r, m, log=None: ([run] * n_runs, {}))
    resid = np.sqrt(rss) * np.ones(1)
    monkeypatch.setattr(cli.kdata, "_make_residual",
                        lambda *a, **k: (None, lambda v: resid, lambda v: 0.0))
    walked = []
    monkeypatch.setattr(cli.walk_mod, "profile", lambda *a, **k: walked.append(k) or (_ for _ in ()).throw(
        AssertionError("the walk must not start")))
    return report, walked


def test_a_residual_that_does_not_reproduce_the_fit_is_refused_before_the_walk(tmp_path, monkeypatch):
    """The in-notebook walk ran over the whole record while the fit was windowed:
    a different objective, and the reference 'moved' for a reason that was not the fit."""
    report, walked = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.3e-5)
    ctx = _ctx(tmp_path, report)
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    with pytest.raises(ToolError, match="different objective"):
        cli._profile(ctx)
    assert walked == []


def test_a_fit_with_several_runs_needs_the_run_named(tmp_path, monkeypatch):
    report, walked = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5, n_runs=2)
    ctx = _ctx(tmp_path, report)
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    with pytest.raises(ToolError, match="--run"):
        cli._profile(ctx)
    assert walked == []


@pytest.mark.parametrize("parameters,match", [
    ({"constants": "k9"}, "cannot walk"),
])
def test_a_parameter_the_walk_cannot_honour_is_refused(tmp_path, monkeypatch, parameters, match):
    report, walked = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5)
    ctx = _ctx(tmp_path, report, parameters)
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    with pytest.raises(ToolError, match=match):
        cli._profile(ctx)
    assert walked == []


def test_a_held_constant_is_not_walked(tmp_path, monkeypatch):
    report, walked = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5)
    report["runs"][0]["pinned"] = {"log10_scale": -2.0}
    ctx = _ctx(tmp_path, report, {"constants": "log10_scale"})
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    with pytest.raises(ToolError, match="held them"):
        cli._profile(ctx)


def test_only_walked_constants_get_a_profile_state(tmp_path, monkeypatch):
    """A held or unwalked constant has no profile: calling it 'no crossing' would read
    as 'unbounded' (the first live walk labelled the HELD scale that way)."""
    from tcat_profile.walk import ProfileResult

    report, _ = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5)
    report["runs"][0]["pinned"] = {"log10_scale": -2.0}
    names = ("k1", "k2", "log10_scale")
    result = ProfileResult(names=names, k_hat=np.array([1.0, 2.0, -2.0]), rss_reference=1e-5,
                           threshold_ratio=1.02, n_eff=100.0, lower=[0.8, None, None],
                           upper=[1.2, None, None], points={n: [] for n in names},
                           best_point=np.array([1.0, 2.0, -2.0]))
    monkeypatch.setattr(cli.walk_mod, "profile", lambda *a, **k: result)
    monkeypatch.setattr(cli.kdata, "constant_bounds", lambda m: [[-8.0, 13.0], [-8.0, 13.0]])
    ctx = _ctx(tmp_path, report, {"constants": "k1"})
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    cli._profile(ctx)
    written = json.loads((ctx.workdir / "profile-report.json").read_text())
    assert written["states"] == {"k1": "two-sided"}
    ensemble = json.loads((ctx.workdir / "ensemble.json").read_text())
    assert ensemble["identifiability"]["states"] == {"k1": "two-sided"}


def test_a_two_sided_walk_conditional_on_an_unidentified_held_scale_is_not_identifiable(
        tmp_path, monkeypatch):
    """The fit marked k1 as determined only through the scale it held at a value the
    anchor did not identify; a two-sided walk at that held value is the same
    conditional statement, so the walk keeps its bounds and does not count k1."""
    from tcat_profile.walk import ProfileResult

    report, _ = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5)
    report["runs"][0]["pinned"] = {"log10_scale": -2.0}
    report["runs"][0]["conditional_on"] = {"k1": ["log10_scale"]}
    names = ("k1", "k2", "log10_scale")
    result = ProfileResult(names=names, k_hat=np.array([1.0, 2.0, -2.0]), rss_reference=1e-5,
                           threshold_ratio=1.02, n_eff=100.0, lower=[0.8, 1.9, None],
                           upper=[1.2, 2.1, None], points={n: [] for n in names},
                           best_point=np.array([1.0, 2.0, -2.0]))
    monkeypatch.setattr(cli.walk_mod, "profile", lambda *a, **k: result)
    monkeypatch.setattr(cli.kdata, "constant_bounds", lambda m: [[-8.0, 13.0], [-8.0, 13.0]])
    ctx = _ctx(tmp_path, report)
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    cli._profile(ctx)
    ident = json.loads((ctx.workdir / "ensemble.json").read_text())["identifiability"]
    assert ident["states"] == {"k1": "two-sided", "k2": "two-sided"}
    assert ident["identifiable"] == ["k2"]
    assert ident["unidentifiable"] == ["k1"]
    assert ident["conditional_on"] == {"k1": ["log10_scale"]}


class _WalkStarted(Exception):
    pass


def test_the_walk_box_for_the_scale_is_the_one_the_fit_recorded(tmp_path, monkeypatch):
    """The scale's box is read from the run's `scale_policy` (the fitter centres it on
    the record's physical value), not the fixed default: a walk in a box the fit was
    not refused outside of reports bounds the fit never had."""
    report, _walked = _patched(monkeypatch, reported_rss=1.0e-5, rss=1.0e-5)
    report["runs"][0]["scale_policy"] = {"policy": "fitted", "bounds": [-3.0, 1.5]}
    monkeypatch.setattr(cli.kdata, "constant_bounds",
                        lambda mech: np.array([[-8.0, 14.0], [-8.0, 14.0]]))
    seen = []

    def walk(residual, theta, bounds, names, **kwargs):
        seen.append(np.asarray(bounds))
        raise _WalkStarted

    monkeypatch.setattr(cli.walk_mod, "profile", walk)
    ctx = _ctx(tmp_path, report)
    ctx.store = SimpleNamespace(get=lambda aid: tmp_path)
    with pytest.raises(_WalkStarted):
        cli._profile(ctx)
    assert seen[0][-1].tolist() == [-3.0, 1.5]
