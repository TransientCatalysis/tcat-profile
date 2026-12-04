"""`tcat-profile`: walk a profile likelihood for one run of a fit, and mint it.

A walk is the sufficient check on a fit's intervals -- pin a constant, re-optimise
every other one, and find where the residual crosses the F-form threshold at the
effective sample size -- and it costs minutes to hours. Until this tool it was an
in-process call whose result lived in a per-machine pickle, so every machine
re-walked it. Minted, it is content-addressed like a fit: the same fit, run and
settings give the same id, and a published walk is a cache hit after a pull.

Three rules this implementation exists to keep:

1. **The residual is the fit's own.** The fit's provenance names its
   specification, its data and its settings (window, time step, censoring,
   solver); the walk rebuilds exactly that residual and REFUSES unless it
   reproduces the RSS the fit reported. A walk over a different objective -- the
   whole record against a windowed fit, which the in-notebook walk did -- moves
   the reference for a reason that is not the fit.
2. **The held set is the fit's.** A constant the fit held (`pinned`, the shared
   scale on every run but the anchor) is held here too and charged no degree of
   freedom; it is not walked.
3. **The best point is consumable.** A walk that finds a lower residual than the
   fit (`reference_moved`) is the profile saying the fit is not at its optimum,
   and the response is a refit. `report.json` carries that point in the shape
   `tcat-fit` reads as an anchor, so the refit is `tcat-fit --in <this>` -- a
   seed, recorded and not audited (contract 0.4.0) -- rather than an in-notebook
   `x0`.

Refuses joint and axial fits by name: their residuals are other code paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tcat_profile import __version__  # noqa: E402
from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point
from tcat_tool.sdk.ensemble import Ensemble
from tcat_tool.sdk.provenance import read_record
from tcat_kinetics import data as kdata
from tcat_kinetics import integrate as kint
from tcat_kinetics import mechanism as mech_mod
from tcat_tool.sdk import short_name

from . import walk as walk_mod
from tcat_kinetics.data import FitInputsError, classify_fit_inputs

#: This repository, stamped into every record this tool writes (not hashed: the
#: identity is the source digest; this says where that source lives).
SPOKE = "tcat-profile"

#: The declaration's defaults. A parameter at its default is canonicalised away so
#: passing it explicitly and leaving it out are one computation and one id.
DEFAULT_LEVEL = 0.95
DEFAULT_REFINE_DECADES = 0.01
#: Every parameter this tool reads. Anything else is refused rather than hashed and
#: ignored. There is no `restarts`: the walk re-optimises every pin from the warm
#: chain and the optimum (the measured noise-floor fix, built into `walk.profile`),
#: and a count nothing implements is not offered.
KNOWN_PARAMETERS = frozenset({"constants", "run", "level", "refine_decades"})
#: The rebuilt residual must reproduce the fit's reported RSS to this relative
#: tolerance, or the walk would be over a different objective.
RSS_RTOL = 1e-6


def _arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--constants", default=None,
                   help="constants to walk, comma-separated by name; default every free one")
    p.add_argument("--run", default=None,
                   help="the fit run to walk, by label; required when the fit has more than one")
    p.add_argument("--level", type=float, default=None, help=f"confidence level (default {DEFAULT_LEVEL})")
    p.add_argument("--refine-decades", type=float, default=None,
                   help=f"bisection resolution of each crossing (default {DEFAULT_REFINE_DECADES})")


def _hashed(args, params: dict) -> dict:
    """The declaration's hashed parameters, canonicalised.

    A default is removed, so passing it and omitting it are one id. `constants` is
    a set -- the walk's order does not change its result -- so it is sorted.
    `run` names which run is walked and is hashed whenever given. Each may be a
    flag or a `--param`; the two disagreeing is refused. An unknown `--param` never
    gets here: the SDK refuses it (`known_parameters`)."""
    out = dict(params)
    for key in ("constants", "run", "level", "refine_decades"):
        value = getattr(args, key)
        if value is None:
            continue
        if key in out and str(out[key]) != str(value):
            raise ToolError(f"{key}: the flag says {value!r} and --param says "
                            f"{out[key]!r}; pass one")
        out[key] = value
    if "constants" in out:
        names = sorted({c.strip() for c in str(out["constants"]).split(",") if c.strip()})
        out["constants"] = ",".join(names)
    if "level" in out:
        out["level"] = float(out["level"])
        if out["level"] == DEFAULT_LEVEL:
            del out["level"]
    if "refine_decades" in out:
        out["refine_decades"] = float(out["refine_decades"])
        if out["refine_decades"] == DEFAULT_REFINE_DECADES:
            del out["refine_decades"]
    return out


def _name(_args, inputs) -> str:
    stem = inputs[0].split("-20")[0] if inputs else "profile"
    parts = [p for p in stem.split("-") if p not in ("fit",)]
    return short_name("-".join(parts)) if parts else "profile"


def _walk_problem(mech, run, censoring, solver):
    """The walk's residual, Jacobian and admissibility closures, from picklable
    inputs, exactly as `_profile` builds them: what a worker process rebuilds
    (`walk.profile(setup=...)`, `tcat_fit.parallel`)."""
    import jax
    import jax.numpy as jnp

    _predict, resid_fn, newton_worst = kdata._make_residual(mech, run, censoring, solver=solver)
    jac_fn = jax.jit(jax.jacfwd(resid_fn))
    return (lambda v: np.asarray(resid_fn(jnp.asarray(v))),
            lambda v: np.asarray(jac_fn(jnp.asarray(v))),
            lambda v: float(newton_worst(jnp.asarray(v))) <= kint.NEWTON_ADMISSIBLE)


def _read_spec(directory: Path) -> dict:
    for candidate in sorted(Path(directory).glob("*.json")):
        if candidate.name == "provenance.json":
            continue
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if "spec_id" in document and "family" in document:
            return document
    raise ToolError(f"the fit's input 0 ({Path(directory).name}) is not a model specification")


def _rebuild_runs(store, record: dict, mech, log=lambda _s: None) -> tuple[list, dict]:
    """The fit's runs, from the artifacts and settings its provenance names.

    Mirrors the fitter: inputs after the specification are data, except a seed --
    a fit anchor, a reduction rung's parent seed, or one the store lacks (a seed is
    recorded, not needed) -- which is skipped (`tcat_kinetics.data.classify_fit_inputs`); the
    recorded window is re-applied. Missing data is refused by name."""
    settings = dict(record.get("parameters", {}))
    dt = float(settings.get("dt", 0.05))
    try:
        sorted_inputs = classify_fit_inputs(store, record)
    except FitInputsError as exc:
        raise ToolError(str(exc)) from None
    for artifact_id, kind, _index in sorted_inputs.seeds:
        log(f"skipping the fit's seed {artifact_id} ({kind})")
    runs = []
    for artifact_id in sorted_inputs.data:
        directory = Path(store.get(artifact_id))
        try:
            runs.append(kdata.run_from(mech, kdata.read_dataset_document(directory),
                                       kdata.read_table(directory), dt))
        except (FileNotFoundError, ValueError) as exc:
            raise ToolError(f"the fit's data input {artifact_id} cannot be read as a "
                            f"run: {exc}") from None
    if settings.get("start_time") is not None or settings.get("end_time") is not None:
        runs = [kdata.window(r, settings.get("start_time"), settings.get("end_time")) for r in runs]
    return runs, settings


def _state(lower, upper, ended=None) -> str:
    """The three-state reading of one walked constant, naming WHY a side has no bound.

    `two-sided` stays bare (it is what `identifiable` is read from). A missing side
    carries its `walk.ProfileResult.ended_because` reason, because "no bound" has
    four causes a reader must tell apart: no crossing within the walk's budget is
    evidence of flatness, while leaving the parameter box, an unintegrable pin, or
    an early break with no bracket is not."""
    ended = ended or {}
    if lower is not None and upper is not None:
        return "two-sided"
    missing = [f"{side}: {ended[side]}" for side, bound in (("lower", lower), ("upper", upper))
               if bound is None and side in ended]
    detail = f" ({', '.join(missing)})" if missing else ""
    if lower is not None or upper is not None:
        return "one-sided" + detail
    return "no crossing" + detail


def _profile(ctx: RunContext) -> None:
    fit_dir = Path(ctx.input_path(0))
    if not (fit_dir / "report.json").exists():
        raise ToolError(f"input 0 ({ctx.inputs[0]}) is not a fit artifact: it has no report.json")
    report = json.loads((fit_dir / "report.json").read_text(encoding="utf-8"))
    if "runs" not in report:
        raise ToolError(
            "a joint (thermodynamically consistent) fit is not implemented here: its residual is "
            "one model across temperature, walked in the physical parameters. This tool walks a "
            "per-temperature fit")
    record = read_record(fit_dir)
    mech = mech_mod.from_document(_read_spec(Path(ctx.store.get(record["inputs"][0]))))
    if mech_mod.spec_reactor(mech):
        raise ToolError("an axial (packed-bed) fit is not implemented here; its residual is "
                        "the bed's, and a full-fidelity walk is not affordable (declaration)")
    runs, settings = _rebuild_runs(ctx.store, record, mech, log=ctx.log)
    entries = report["runs"]
    if len(entries) != len(runs):
        raise ToolError(f"the fit reports {len(entries)} runs and its provenance rebuilt {len(runs)}")
    wanted = ctx.parameters.get("run")
    if wanted is None:
        if len(entries) != 1:
            raise ToolError("the fit has runs " + ", ".join(e["label"] for e in entries)
                            + "; name the one to walk with --run")
        index = 0
    else:
        labels = [e["label"] for e in entries]
        if wanted not in labels:
            raise ToolError(f"no run {wanted!r} in this fit; its runs are {labels}")
        index = labels.index(wanted)
    entry, run = entries[index], runs[index]

    names = list(entry["constants"]) + [kdata.SCALE_PIN_NAME]
    theta = np.r_[np.asarray(entry["log10_k"], float), float(entry["log10_scale"])]
    held = {str(k): float(v) for k, v in (entry.get("pinned") or {}).items()}
    only = None
    if ctx.parameters.get("constants"):
        only = [c for c in str(ctx.parameters["constants"]).split(",") if c]
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise ToolError(f"cannot walk {unknown}: the fit's parameters are {names}")
        if set(only) & set(held):
            raise ToolError(f"cannot walk {sorted(set(only) & set(held))}: the fit held them, "
                            "so they have no profile")

    censoring = settings.get("censoring", "ignore")
    solver = settings.get("solver")
    _predict, resid_fn, newton_worst = kdata._make_residual(mech, run, censoring, solver=solver)
    import jax
    import jax.numpy as jnp

    jac_fn = jax.jit(jax.jacfwd(resid_fn))

    def residual(v):
        return np.asarray(resid_fn(jnp.asarray(v)))

    # Exactly rounded (a BLAS dot product's last bit depends on the
    # buffer's alignment), the same reduction every re-optimisation's RSS uses.
    from tcat_fit.parallel import sum_of_squares

    rss = sum_of_squares(residual(theta))
    reported = float(entry["objective_sum_of_squares"])
    if not np.isclose(rss, reported, rtol=RSS_RTOL, atol=0.0):
        raise ToolError(
            f"the rebuilt residual gives RSS {rss:.9g} at the fit's optimum and the fit reported "
            f"{reported:.9g}: the walk would be over a different objective, so it is refused")
    ctx.log(f"walking {entry['label']} at {run.temperature_K - 273.15:.0f} C: residual reproduced "
            f"(RSS {rss:.6g}), held {sorted(held) or 'nothing'}, solver {solver or kint.DEFAULT_SOLVER}")

    # The scale's box is the one the fit RECORDED for this run (centred on the
    # record's physical value when it states one), not the fixed default: a walk in
    # a different box than the fit was refused outside would report a bound the fit
    # never had, or miss one it did.
    bounds = np.vstack([np.array(kdata.constant_bounds(mech), float),
                        np.array([kdata.fitted_scale_box(entry.get("scale_policy"))])])
    level = float(ctx.parameters.get("level", DEFAULT_LEVEL))
    refine = float(ctx.parameters.get("refine_decades", DEFAULT_REFINE_DECADES))
    result = walk_mod.profile(
        residual, theta, bounds, names, jacobian_np=lambda v: np.asarray(jac_fn(jnp.asarray(v))),
        channel_residuals=lambda v: [residual(v)], pins=held or None, only=only, level=level,
        refine_decades=refine,
        admissible=lambda v: float(newton_worst(jnp.asarray(v))) <= kint.NEWTON_ADMISSIBLE,
        log=ctx.log,
        # the same three closures, rebuilt in each worker: the chains run concurrently
        setup=_walk_problem, setup_args=(mech, run, censoring, solver))

    # Only what was walked has a profile state. A held constant was never walked,
    # and an unwalked one has no bound sought: labelling either "no crossing" would
    # read as "unbounded", which is a finding nobody made.
    walked = list(only) if only is not None else [n for n in names if n not in held]
    ended = {n: dict(result.ended_because.get(n, {})) for n in walked}
    states = {n: _state(result.lower[names.index(n)], result.upper[names.index(n)], ended[n])
              for n in walked}
    # A bound found with a held parameter fixed is a bound at that value. Where the
    # fit records that a constant is determined ONLY through a held value it did not
    # identify (`conditional_on`: the anchor's undetermined scale), a two-sided walk
    # is still that conditional statement, so the constant is not counted
    # identifiable; the walk and its bounds are kept, labelled.
    conditional = {str(k): list(v) for k, v in (entry.get("conditional_on") or {}).items()
                   if k in states}
    identified = [n for n, s in states.items() if s == "two-sided" and n not in conditional]
    best = np.asarray(result.best_point if result.best_point is not None else theta, float)
    ctx.log(f"reference moved {result.reference_moved:.2%}; "
            + ", ".join(f"{n} {s}" for n, s in states.items()))

    profile_report = {
        **result.as_dict(),
        "fit": ctx.inputs[0], "run": entry["label"], "temperature_K": float(run.temperature_K),
        "walked": walked, "states": states, "ended_because": ended, "held": held,
        "conditional_on": conditional,
        "best_point": [float(v) for v in best],
        "rss_at_fit_optimum": rss,
        "admissibility": f"every re-optimisation gated on the integrator certificate <= "
                         f"{kint.NEWTON_ADMISSIBLE:g}",
        "threshold_form": "F-form at the effective sample size n/tau",
    }
    (ctx.workdir / "profile-report.json").write_text(
        json.dumps(profile_report, indent=2) + "\n", encoding="utf-8")

    # `report.json` in the shape tcat-fit reads as an anchor: the walk's best point
    # for the one run it walked. A refit seeded here is the response to a moved
    # reference, and it is a seed: recorded, not audited against a lockfile.
    anchor = {"source": f"tcat-profile best point of {ctx.inputs[0]}, run {entry['label']}",
              "reference_moved": float(result.reference_moved),
              "runs": [{"label": entry["label"], "temperature_K": float(run.temperature_K),
                        "constants": list(entry["constants"]),
                        "log10_k": [float(v) for v in best[:-1]],
                        "log10_scale": float(best[-1]), "pinned": held}]}
    (ctx.workdir / "report.json").write_text(json.dumps(anchor, indent=2) + "\n", encoding="utf-8")

    Ensemble(
        method="profile_likelihood",
        parameter_names=names,
        point_estimate=[float(v) for v in theta],
        samples=[[float(v) for v in theta]],
        parameter_transform="log10",
        approximation="profiled",
        identifiability={
            "criterion": (f"profile likelihood: the residual crosses the F-form threshold at "
                          f"{level:g} on both sides, at effective n {result.n_eff:.0f}"),
            "identifiable": identified,
            "unidentifiable": [n for n in states if n not in identified],
            "conditional_on": conditional,
            "states": states,
            "ended_because": ended,
            "lower": {n: result.lower[names.index(n)] for n in walked},
            "upper": {n: result.upper[names.index(n)] for n in walked},
            "reference_moved": float(result.reference_moved),
        },
        notes=("A profile carries BOUNDS, not samples: the one sample row is the fit's optimum. "
               "Read identifiability.lower/upper, the three-state `states` and, per side, "
               "`ended_because` (crossed, crossed-at-bracket-edge, no-crossing, left-the-box, "
               "unintegrable, early-break); profile-report.json holds the walk itself. "
               "Every bound holds what the fit held at its value; a constant in "
               "`conditional_on` was determined only through such a value that the fit did "
               "not identify, and is not counted identifiable whatever its state."),
    ).write(ctx.workdir)


PROFILE = Tool(
    spoke=SPOKE,
    version=__version__,
    libraries=("tcat_kinetics", "tcat_fit"),
    name="tcat-profile",
    prefix="prof",
    help="Walk a profile likelihood for one run of a per-temperature fit; mints the bounds.",
    epilog=("Rebuilds the fit's own residual from its provenance and refuses unless it "
            "reproduces the reported RSS; holds what the fit held; gates every "
            "re-optimisation on the integrator certificate. report.json is an anchor "
            "tcat-fit can refit from when the reference moved."),
    run=_profile,
    min_inputs=1,
    max_inputs=1,
    add_arguments=_arguments,
    hashed_parameters=_hashed,
    known_parameters=KNOWN_PARAMETERS,
    artifact_name=_name,
    default_durability="durable",
    notes="tcat-profile. Gradientless per-temperature fits only.",
)

profile_main = entry_point(PROFILE)
