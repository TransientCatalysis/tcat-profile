"""Profile likelihood: the bounds the data actually supports.

The walk behind `tcat-profile`. Promoted from the axial notebook's prototype
(2026-08-29) with its measured noise problems fixed, and moved here from
`tcat_coox.profile` on 2026-10-01 so a tool can mint it (a campaign implements no
tool; `tcat_coox.profile` re-exports this module). A profile walks one constant away from the optimum,
re-optimising all the others at every pin, and reports where the fit genuinely
degrades -- the assumption-light replacement for a linearized interval on a
ridged, non-quadratic objective, and the honest translation of "flagged
unidentifiable" into "bounded below at X, unbounded above".

Three corrections, each of which the prototype measured the absence of:

1. **The threshold is the F-form at the EFFECTIVE sample size.** The noise
   level is estimated, not known, and PRBS residuals are autocorrelated; the
   naive Delta-chi2 = 3.84 cutoff reads ~25-30% too tight on a windowed fit and
   approaches sqrt(tau) ~ 3.5 too tight on CO2-dominated records.
2. **Every re-optimisation is best-of-two starts** (warm chain and the
   optimum), because a single budgeted start measured a 5-15% noise floor --
   larger than the 3% threshold it was resolving.
3. **The reference RSS is the best value seen ANYWHERE in the study.** The
   prototype's profiles dipped below 1.0 because the base fit was not the
   floor; ratios against a moving floor are meaningless. If the walks find a
   point materially below the base optimum, the result says so
   (``reference_moved``) instead of quietly normalising it away.

Crossings are bracketed and then bisected to ``refine_decades`` rather than
interpolated across a 0.4-decade scan step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats


# The threshold machinery moved to `tcat_fit.threshold` on 2026-09-28 (a tool
# spoke needs it and may not import a campaign); re-exported here unchanged so
# every pipeline and test that reads it off this module keeps working.
from tcat_fit.threshold import (  # noqa: E402,F401
    effective_n,
    f_form_threshold,
    integrated_autocorrelation,
)


@dataclass
class ProfileResult:
    names: tuple
    k_hat: np.ndarray
    rss_reference: float
    threshold_ratio: float
    n_eff: float
    lower: list          # per constant: float or None (unbounded in scan)
    upper: list
    points: dict         # name -> [(pin, rss_ratio)]
    reference_moved: float = 0.0   # (rss_hat - best seen)/rss_hat, if > 0
    #: The vector at which the best RSS was seen, so a moved reference can be
    #: inspected rather than only reported: is it a better optimum, or a
    #: trajectory the implicit solve did not converge on?
    best_point: np.ndarray = None
    #: name -> held value, for parameters that were not estimated. Their rows
    #: carry no bound because none was sought: a held parameter has no profile,
    #: and reporting one would be reporting the walk's own assumption back.
    pinned: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)

    def half_width(self, j) -> float:
        sides = [abs(float(self.k_hat[j]) - b)
                 for b in (self.lower[j], self.upper[j]) if b is not None]
        return max(sides) if sides else float("nan")

    def as_dict(self) -> dict:
        return {
            "constants": list(self.names),
            "optimum_log10": [float(v) for v in self.k_hat],
            "rss_reference": float(self.rss_reference),
            "threshold_ratio": float(self.threshold_ratio),
            "effective_n": float(self.n_eff),
            "lower_95": [None if v is None else float(v) for v in self.lower],
            "upper_95": [None if v is None else float(v) for v in self.upper],
            "reference_moved": float(self.reference_moved),
            "pinned": {str(k): float(v) for k, v in self.pinned.items()},
            "points": {n: [[float(a), float(b)] for a, b in pts]
                       for n, pts in self.points.items()},
            "settings": dict(self.settings),
        }


def _reopt(problem, j, pin, warm, k_hat, bounds, unheld, max_nfev, names, lines):
    residual_np, jacobian_np, admissible = problem
    # Every UNHELD constant re-optimises, not only the walked ones. Until
    # 2026-09-07 this read `walked`, so `only=[a, b]` froze every other
    # constant at the optimum and the walk answered a CONDITIONAL question
    # while the docstring promised a profile -- two constants came back
    # with the identical width, narrower than their linearised ones.
    free_idx = [i for i in unheld if i != j]

    def scatter(v):
        # Start from the optimum so the HELD slots carry their values;
        # every other slot is overwritten below.
        full = k_hat.copy()
        full[free_idx] = v
        full[j] = pin
        return full

    def reduced(v):
        return residual_np(scatter(v))

    kwargs = {}
    if jacobian_np is not None:
        def reduced_jac(v):
            return np.asarray(jacobian_np(scatter(v)))[:, free_idx]
        kwargs["jac"] = reduced_jac
    else:
        kwargs["diff_step"] = 1e-4

    best = None
    for start in {tuple(np.asarray(w)[free_idx]) for w in warm}:
        # A pin far enough out can make the model unintegrable (non-finite
        # residual or Jacobian); that is the profile's honest END in this
        # direction, not an error -- same treatment as the fitters'
        # multistart loops.
        try:
            sol = optimize.least_squares(
                reduced, np.clip(start, bounds[free_idx, 0],
                                 bounds[free_idx, 1]),
                bounds=(bounds[free_idx, 0], bounds[free_idx, 1]),
                x_scale="jac", max_nfev=max_nfev, **kwargs)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(sol.cost):
            continue
        if admissible is not None and not admissible(scatter(sol.x)):
            lines.append(f"{names[j]} {pin:+.2f}: re-optimisation left the solution "
                         "manifold; start discarded")
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        fallback = (np.asarray(warm[0])[free_idx] if len(warm)
                    else k_hat[free_idx])
        return float("inf"), scatter(fallback)
    # Exactly rounded, so the walk's RSS does not depend on which process
    # re-optimised (tcat_fit.parallel.sum_of_squares).
    from tcat_fit import parallel as _parallel

    return _parallel.sum_of_squares(best.fun), scatter(best.x)


def _walk_chain(problem, unit):
    """One constant's walk in one direction: a `tcat_fit.parallel` unit.

    Returns the steps it took, `(pin, rss, point)` in order, and the progress
    lines the serial walk would have logged, in order, for the caller to replay.
    """
    (j, direction, k_hat, bounds, unheld, step_decades, max_steps, max_nfev,
     threshold, rss_ref, names) = unit
    name = names[j]
    steps, lines = [], []
    warm_full = k_hat.copy()
    for s in range(1, max_steps + 1):
        pin = float(k_hat[j]) + direction * step_decades * s
        if pin < bounds[j, 0] or pin > bounds[j, 1]:
            break
        rss, at = _reopt(problem, j, pin, (warm_full, k_hat), k_hat, bounds, unheld,
                         max_nfev, names, lines)
        if not np.isfinite(rss):
            lines.append(f"{name} {pin:+.2f}: model unintegrable; direction ends")
            break
        warm_full = at
        steps.append((pin, rss, at))
        lines.append(f"{name} {pin:+.2f}: rss {rss:.5g}")
        if rss > threshold * rss_ref * 1.5:
            break
    return steps, lines


def _crossing(problem, unit):
    """Where one side of one constant's profile crosses the threshold: a
    `tcat_fit.parallel` unit. The bracket from the walk is bisected to
    `refine_decades`; None when the walk found no bracket on that side."""
    (j, direction, ratio_pts, threshold, refine_decades, reference, k_hat, bounds,
     unheld, max_nfev, names) = unit
    lines = []
    side = [(pin, r) for pin, r in ratio_pts
            if direction * (pin - float(k_hat[j])) >= 0]
    side.sort(key=lambda t: direction * t[0])
    for (x0, r0_), (x1, r1_) in zip(side, side[1:]):
        if (r0_ - threshold) * (r1_ - threshold) < 0:
            lo_pin, hi_pin = sorted((x0, x1))
            # bisect the bracket
            while hi_pin - lo_pin > refine_decades:
                mid = 0.5 * (lo_pin + hi_pin)
                rss, _ = _reopt(problem, j, mid, (k_hat,), k_hat, bounds, unheld, max_nfev,
                                names, lines)
                r_mid = rss / reference
                below = (r_mid < threshold)
                if (direction > 0) == below:
                    lo_pin = mid
                else:
                    hi_pin = mid
            return 0.5 * (lo_pin + hi_pin), lines
    return None, lines


def profile(residual_np, k_hat, bounds, names, *, channel_residuals,
            jacobian_np=None, pins=None, only=None, step_decades=0.4,
            max_steps=10,
            refine_decades=0.05, max_nfev=100, level=0.95,
            admissible=None, log=lambda s: None, setup=None,
            setup_args=()) -> ProfileResult:
    """Walk every estimated constant's profile.

    ``residual_np(v) -> np.ndarray`` is the fit's own weighted residual over
    the full parameter vector; ``channel_residuals(v) -> [np.ndarray, ...]``
    returns the PLAIN per-channel residuals used for the autocorrelation
    (the objective's own segments, so n_eff matches what was fitted).
    ``jacobian_np(v) -> (n, p)`` is optional; pass the fit's own (audited)
    Jacobian closure to make each re-optimisation ~7x cheaper than scipy's
    internal finite differences on an expensive residual.

    ``admissible(v) -> bool`` is the integrator's convergence certificate at
    the full vector. A re-optimisation that lands on an inadmissible point is
    discarded exactly like a non-finite one: an unconverged trajectory fits
    better than any solution of the equations (fragile 47), so without this
    gate the walk finds one, reports the reference "moved" by tens of per
    cent, and every bound is measured against a non-solution.

    ``pins`` names the constants the FIT held (``FitResult.pinned``, minus the
    scale slot). They are held here too, and doing so has three separate
    consequences that all have to be right together: a held constant is not
    walked (its profile would be a walk away from a value nothing re-optimises
    back toward), it is held during every OTHER constant's re-optimisation (so
    the profile answers the same conditional question the fit did), and it does
    not count toward ``p`` in the F-form threshold -- a parameter that consumed
    no degree of freedom cannot be charged one.

    ``setup(*setup_args) -> (residual_np, jacobian_np, admissible)`` rebuilds
    those three from picklable inputs; given, the (constant, direction) chains run
    concurrently in worker processes (`tcat_fit.parallel`, `TCAT_WORKERS`), with
    the result identical to the serial walk. Without it the walk is serial.
    """
    k_hat = np.asarray(k_hat, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    p_total = len(k_hat)

    order = {str(n): i for i, n in enumerate(names)}
    held = {}
    for key, value in dict(pins or {}).items():
        if key not in order:
            raise ValueError(
                f"pinned constant {key!r} is not among the profiled names: "
                f"{list(names)}")
        j = order[key]
        if abs(float(k_hat[j]) - float(value)) > 1e-6:
            raise ValueError(
                f"pinned {key} = {float(value):.6g} but the optimum carries "
                f"{float(k_hat[j]):.6g}; the walk must start from the point "
                f"the fit actually reached")
        held[j] = float(value)
    unheld = [i for i in range(p_total) if i not in held]
    walked = list(unheld)
    # `p` is the number of constants CONSUMING a degree of freedom, which is
    # every unheld one -- not the number this call happens to walk.
    p = len(unheld)
    if only is not None:
        # Walk a subset while leaving every other constant FREE to re-optimise.
        # Different from `pins` in both directions: those constants are held
        # during the walk and drop out of `p`; these are neither. Used to afford
        # a profile on a full parameter set, where walking all of them costs
        # hours and the question is usually about two or three.
        wanted = set()
        for name in only:
            key = str(name)
            if key not in order:
                raise ValueError(
                    f"cannot walk {key!r}: not a constant of this mechanism "
                    f"({list(names)})")
            wanted.add(order[key])
        walked = [i for i in walked if i in wanted]
    if not walked:
        raise ValueError("every constant is pinned; there is nothing to walk")

    segments = channel_residuals(k_hat)
    n_eff = effective_n(segments)
    threshold = f_form_threshold(n_eff, p, level=level)

    r0 = residual_np(k_hat)
    rss_ref = float(r0 @ r0)
    best_seen = rss_ref
    best_point = k_hat.copy()

    # Each (constant, direction) chain is a warm-started walk -- sequential within
    # itself, independent of every other chain -- so the chains are the units
    # that run concurrently (`tcat_fit.parallel`). They are replayed below in the
    # serial order (constant by constant, downward then upward), so the running
    # minimum `best_seen` is updated exactly as the serial walk updated it.
    problem = (residual_np, jacobian_np, admissible)
    units = [(j, direction, k_hat, bounds, unheld, step_decades, max_steps, max_nfev,
              threshold, rss_ref, names)
             for j in walked for direction in (-1.0, +1.0)]
    if setup is not None:
        from tcat_fit import parallel as _parallel

        chains = _parallel.map_units(_walk_chain, units, setup=setup, setup_args=setup_args,
                                     problem=problem, log=log)
    else:
        chains = [_walk_chain(problem, u) for u in units]

    raw = {}
    chain = iter(chains)
    for j in walked:
        name = names[j]
        pts = [(float(k_hat[j]), rss_ref)]
        for _direction in (-1.0, +1.0):
            steps, lines = next(chain)
            for pin, rss, at in steps:
                if rss < best_seen:
                    best_seen, best_point = rss, np.asarray(at, float).copy()
                pts.append((pin, rss))
            for line in lines:
                log(line)
        raw[name] = sorted(pts)

    # Normalise against the best point seen anywhere -- a ratio against a
    # reference the study itself undercut is not a likelihood ratio.
    reference = min(rss_ref, best_seen)
    moved = (rss_ref - best_seen) / rss_ref if best_seen < rss_ref else 0.0

    lower, upper, points = [], [], {}
    walked_set = set(walked)
    # Each bound is bisected from its bracket, independently of every other
    # bound once `reference` is known: a second set of units, replayed in the
    # serial order (constant by constant, lower then upper).
    crossing_units, crossing_slots = [], []
    for j, name in enumerate(names):
        if j in held or j not in walked_set:
            # No bound is reported for a constant that was not walked, whether
            # because it was HELD or because `only` did not ask for it. The
            # one-sided statement its own evidence supports belongs in the
            # report, not here (Raue et al. 2009).
            points[name] = [(float(k_hat[j]), 1.0)]
            continue
        ratio_pts = [(pin, rss / reference) for pin, rss in raw[name]]
        points[name] = ratio_pts
        for direction in (-1.0, +1.0):
            crossing_slots.append((j, direction))
            crossing_units.append((j, direction, ratio_pts, threshold, refine_decades, reference,
                                   k_hat, bounds, unheld, max_nfev, names))
    if setup is not None and crossing_units:
        from tcat_fit import parallel as _parallel

        crossed = _parallel.map_units(_crossing, crossing_units, setup=setup,
                                      setup_args=setup_args, problem=problem, log=log)
    else:
        crossed = [_crossing(problem, u) for u in crossing_units]
    found = {}
    for slot, (value, lines) in zip(crossing_slots, crossed):
        for line in lines:
            log(line)
        found[slot] = value
    for j, name in enumerate(names):
        lower.append(found.get((j, -1.0)))
        upper.append(found.get((j, +1.0)))

    return ProfileResult(
        names=tuple(names), k_hat=k_hat, rss_reference=reference,
        threshold_ratio=threshold, n_eff=n_eff,
        lower=lower, upper=upper, points=points, reference_moved=moved,
        best_point=best_point,
        pinned={str(names[j]): v for j, v in sorted(held.items())},
        settings={"step_decades": step_decades, "max_steps": max_steps,
                  "admissibility_gated": admissible is not None,
                  "refine_decades": refine_decades, "max_nfev": max_nfev,
                  "level": level, "restarts": "chain+optimum",
                  "n_parameters": p, "n_pinned": len(held)})
