"""Profile likelihood, checked against the one case with an exact answer.

For a LINEAR least-squares model the profiled RSS is exactly
``RSS_hat + delta^2 / [(J^T J)^{-1}]_jj``, so the 95% profile bound is
``sqrt((ratio-1) * RSS_hat * C_jj)`` in closed form -- the walker, the
bracketing, and the bisection all have to reproduce it or they are wrong in
a way no real problem would reveal cleanly.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcat_fit import threshold as th
from tcat_profile import walk as pf


def _linear_problem(seed=3):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(60, 3))
    x_true = np.array([0.5, -0.3, 1.2])
    b = A @ x_true + 0.05 * rng.normal(size=60)
    x_hat, *_ = np.linalg.lstsq(A, b, rcond=None)

    def residual(v):
        return A @ np.asarray(v) - b

    return A, b, np.asarray(x_hat), residual


def test_profile_bounds_match_the_closed_form_on_a_linear_model():
    A, b, x_hat, residual = _linear_problem()
    r0 = residual(x_hat)
    rss = float(r0 @ r0)
    C = np.linalg.inv(A.T @ A)

    result = pf.profile(
        residual, x_hat, np.array([[-10.0, 10.0]] * 3),
        ("a", "b", "c"),
        channel_residuals=lambda v: [residual(v)],
        step_decades=0.2, refine_decades=0.02, max_nfev=200)

    for j in range(3):
        exact = np.sqrt((result.threshold_ratio - 1.0) * rss * C[j, j])
        for bound in (result.lower[j], result.upper[j]):
            assert bound is not None, (j, "bound not found")
            measured = abs(bound - x_hat[j])
            assert abs(measured - exact) < 0.03, (j, measured, exact)


def test_a_parameter_the_model_never_sees_is_unbounded():
    A, b, x_hat, _residual = _linear_problem()

    def residual4(v):
        return A @ np.asarray(v)[:3] - b       # 4th parameter inert

    result = pf.profile(
        residual4, np.r_[x_hat, 0.0], np.array([[-3.0, 3.0]] * 4),
        ("a", "b", "c", "inert"),
        channel_residuals=lambda v: [residual4(v)],
        step_decades=0.5, max_steps=5)
    assert result.lower[3] is None and result.upper[3] is None


def test_a_better_point_found_mid_walk_moves_the_reference_and_says_so():
    """Ratios against a reference the study itself undercut are not
    likelihood ratios; the result must renormalise AND report the move."""
    A, b, x_hat, residual = _linear_problem()
    off = x_hat + np.array([0.3, -0.2, 0.25])   # deliberately not the optimum

    result = pf.profile(
        residual, off, np.array([[-10.0, 10.0]] * 3),
        ("a", "b", "c"),
        channel_residuals=lambda v: [residual(v)],
        step_decades=0.2, max_steps=8)
    assert result.reference_moved > 0.0
    r_off = residual(off)
    assert result.rss_reference < float(r_off @ r_off)


def test_the_autocorrelation_time_of_white_noise_is_about_one():
    rng = np.random.default_rng(0)
    tau = th.integrated_autocorrelation(rng.normal(size=4000))
    assert 0.8 < tau < 1.5, tau


def test_the_autocorrelation_time_of_an_ar1_series_is_its_known_value():
    """AR(1) with coefficient rho has tau = (1+rho)/(1-rho); rho=0.9 -> 19."""
    rng = np.random.default_rng(1)
    rho, n = 0.9, 200_000
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    tau = th.integrated_autocorrelation(x)
    assert 15.0 < tau < 23.0, tau


def test_the_f_form_threshold_is_wider_than_naive_chi_squared():
    naive = 1.0 + 3.841 / (200 - 8)
    corrected = th.f_form_threshold(130.0, 8)
    assert corrected > naive


def test_a_pinned_parameter_is_held_during_every_walk_and_leaves_the_dof():
    """Three consequences of a hold, all of which have to be right together:
    the held constant is not walked, it stays held while every other constant
    re-optimises, and it stops counting toward p in the F-form threshold. The
    middle one is visible in the closed form: with c held, a's profile bound
    is set by the two-parameter inverse, which is TIGHTER than the three."""
    A, b, x_hat, residual = _linear_problem()
    r0 = residual(x_hat)
    rss = float(r0 @ r0)

    result = pf.profile(
        residual, x_hat, np.array([[-10.0, 10.0]] * 3), ("a", "b", "c"),
        channel_residuals=lambda v: [residual(v)],
        pins={"c": float(x_hat[2])},
        step_decades=0.2, refine_decades=0.02, max_nfev=200)

    assert result.pinned == {"c": pytest.approx(float(x_hat[2]))}
    assert result.lower[2] is None and result.upper[2] is None
    assert result.points["c"] == [(pytest.approx(float(x_hat[2])), 1.0)]
    assert result.settings["n_parameters"] == 2
    assert result.threshold_ratio == pytest.approx(
        th.f_form_threshold(result.n_eff, 2))

    conditional = np.linalg.inv(A[:, :2].T @ A[:, :2])
    marginal = np.linalg.inv(A.T @ A)
    for j in (0, 1):
        exact = np.sqrt((result.threshold_ratio - 1.0) * rss * conditional[j, j])
        assert abs(abs(result.upper[j] - x_hat[j]) - exact) < 0.03
        assert conditional[j, j] < marginal[j, j]


def test_a_pin_that_disagrees_with_the_optimum_is_refused_by_name():
    """The walk normalises against the optimum's own RSS. Starting it from a
    point the fit did not reach makes every ratio a comparison with something
    that was never optimised."""
    _A, _b, x_hat, residual = _linear_problem()
    with pytest.raises(ValueError, match="pinned c ="):
        pf.profile(residual, x_hat, np.array([[-10.0, 10.0]] * 3),
                   ("a", "b", "c"),
                   channel_residuals=lambda v: [residual(v)],
                   pins={"c": float(x_hat[2]) + 0.5})


def test_an_unintegrable_pin_ends_the_direction_instead_of_crashing():
    """Beyond some pin the model may return NaN (a stiff blow-up); the walk
    must record the bound it found and stop, never raise -- measured on the
    windowed bed fit, where k1 pinned far enough up is unintegrable."""
    A, b, x_hat, residual = _linear_problem()

    def fragile(v):
        r = residual(v)
        if np.asarray(v)[0] > x_hat[0] + 0.5:
            return r * np.nan
        return r

    result = pf.profile(
        fragile, x_hat, np.array([[-10.0, 10.0]] * 3), ("a", "b", "c"),
        channel_residuals=lambda v: [residual(v)],
        step_decades=0.2, max_steps=8)
    assert result.upper[0] is not None or result.points["a"][-1][0] <= x_hat[0] + 0.6


def test_only_walks_a_subset_while_the_rest_stay_free():
    """`only` and `pins` are different in both directions: a pinned constant is
    held during every re-optimisation and drops out of the F-form `p`; one
    merely not walked is neither. Confounding them would answer the CONDITIONAL
    question while claiming the full-model one."""
    import numpy as _np

    from tcat_profile import walk as _pf

    A = _np.array([[1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [0.0, 0.4, 1.0],
                   [0.5, 0.0, 0.7], [0.2, 0.3, 0.1]])
    # A residual that does NOT vanish at the optimum: the profile reports a
    # ratio against the optimum's RSS, so a perfect fit has no scale to measure
    # against.
    b = _np.array([0.3, -0.2, 0.15, 0.05, -0.1])
    k_hat = _np.linalg.lstsq(A, b, rcond=None)[0]
    resid = lambda v: A @ _np.asarray(v) - b
    chan = lambda v: [resid(v)]
    bounds = [(-4.0, 4.0)] * 3
    names = ["a", "b", "c"]

    out = _pf.profile(resid, k_hat, bounds, names, channel_residuals=chan,
                      only=["b"], max_steps=4)
    assert out.pinned == {}, "nothing is HELD when `only` is used"
    assert out.lower[1] is not None or out.upper[1] is not None
    for j in (0, 2):
        assert out.lower[j] is None and out.upper[j] is None, \
            "an unwalked constant reports no bound"
    # p counts every free constant, not the one walked.
    assert out.settings["n_parameters"] == 3
    # And the unwalked constants must actually RE-OPTIMISE during b's walk: the
    # subset profile of b equals the full profile of b, because in both every
    # other constant is free. Until 2026-09-07 `only` froze them, so this walk
    # answered the conditional question -- narrower -- and nothing here noticed,
    # because the assertions above are true of both behaviours.
    full = _pf.profile(resid, k_hat, bounds, names, channel_residuals=chan,
                       max_steps=4)
    for side in ("lower", "upper"):
        a, b_ = getattr(out, side)[1], getattr(full, side)[1]
        assert (a is None) == (b_ is None)
        if a is not None:
            assert abs(a - b_) <= out.settings["refine_decades"], (side, a, b_)
    # Conditional (a, c held) is provably narrower on a correlated linear model.
    held = _pf.profile(resid, k_hat, bounds, names, channel_residuals=chan,
                       pins={"a": float(k_hat[0]), "c": float(k_hat[2])}, max_steps=4)
    assert (held.upper[1] - held.lower[1]) < (out.upper[1] - out.lower[1]) - 1e-9, \
        "the subset walk is no wider than the conditional one: `only` is freezing"


def test_a_reoptimisation_that_leaves_the_solution_manifold_is_discarded():
    """`admissible` is the integrator's certificate. Without it the walk finds the
    unconverged trajectories that outfit every solution: measured 2026-09-07 on
    real PRBS data, the reference "moved" by tens of per cent to a non-solution."""
    import numpy as _np

    from tcat_profile import walk as _pf

    A = _np.array([[1.0, 0.2], [0.1, 1.0], [0.5, 0.7], [0.2, 0.3]])
    b = _np.array([0.3, -0.2, 0.15, -0.1])
    k_hat = _np.linalg.lstsq(A, b, rcond=None)[0]
    resid = lambda v: A @ _np.asarray(v) - b
    chan = lambda v: [resid(v)]
    bounds = [(-4.0, 4.0)] * 2
    # Declare every point with b moved more than 0.3 from the optimum inadmissible:
    # the walk of a must then end where its re-optimised b would cross that line.
    gate = lambda v: abs(v[1] - k_hat[1]) <= 0.3
    open_walk = _pf.profile(resid, k_hat, bounds, ["a", "b"], channel_residuals=chan,
                            only=["a"], max_steps=6)
    gated = _pf.profile(resid, k_hat, bounds, ["a", "b"], channel_residuals=chan,
                        only=["a"], max_steps=6, admissible=gate)
    assert gated.settings["admissibility_gated"] and not open_walk.settings["admissibility_gated"]
    assert gate(gated.best_point), "the best point recorded is one the gate refused"
    # The gate must BIND on the open walk (else this test is vacuous), and the
    # gated walk must stop short of where the open one went: a direction whose
    # every start is refused ends, exactly as an unintegrable pin ends it.
    reopt_b = lambda a_pin: (b - A[:, 0] * a_pin) @ A[:, 1] / (A[:, 1] @ A[:, 1])
    open_pins = [p for p, _ in open_walk.points["a"]]
    assert any(not gate([p, reopt_b(p)]) for p in open_pins), "gate never binding"
    assert len(gated.points["a"]) < len(open_walk.points["a"]), \
        (gated.points["a"], open_walk.points["a"])


def test_the_walk_reads_the_threshold_off_the_fitters_module_not_a_copy():
    """One F-form threshold and one effective sample size for the reduction gate and
    the profile: a copy here would drift. (This check used to live in tcat-fit's
    tests, which would skip it wherever this downstream tool is not installed.)"""
    from tcat_fit import threshold
    from tcat_profile import walk

    assert walk.f_form_threshold is threshold.f_form_threshold
    assert walk.effective_n is threshold.effective_n
