"""Sort a fit's provenance inputs into specification, data and seeds.

Every tool that rebuilds a fit's residual from its provenance (this one, the
reduction ladder, the fitter itself) has to answer the same question about each
input after the specification: is it data, or a seed? A seed is RECORDED but not
NEEDED (contract 0.4.0: an anchor is a seed, not audited), so a store may lack it;
data is needed, so its absence must refuse. Each tool used to answer this inline,
and they drifted: the profile and the reduction tool knew a fit anchor
(`report.json`, no `dataset.json`) but not a reduction rung's parent seed
(`reduce-report.json`, no `dataset.json`), and fell through to reading the seed as
a dataset -- a FileNotFoundError traceback instead of an answer.

This module is stdlib-only on purpose: it belongs in the kinetics library's data
module, where every such tool can import it, and lives here until it moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Artifact-id prefixes of the tools whose artifacts a fit takes only as SEEDS, never
#: as data: a fit (its report is an anchor), a profile (its report.json is an anchor
#: carrying the walk's best point), a reduction (its parent-seed.json). An absent
#: input with one of these prefixes was a seed, so the residual does not need it.
SEED_PREFIXES = ("fit", "prof", "red")

ANCHOR = "anchor"            # report.json and no dataset.json
PARENT_SEED = "parent-seed"  # reduce-report.json and no dataset.json
ABSENT_SEED = "absent-seed"  # not in this store; a seed by its minting tool


class FitInputsError(ValueError):
    """The fit's inputs cannot be sorted, or a needed one is missing. The message
    names the input."""


@dataclass(frozen=True)
class FitInputs:
    #: input 0: the specification (a tcat-spec artifact, or a reduction's child)
    spec: str
    #: the data inputs, in provenance order -- the runs the residual is built from
    data: tuple
    #: (artifact id, kind) for every seed, kind one of ANCHOR, PARENT_SEED, ABSENT_SEED
    seeds: tuple


def classify_fit_inputs(store, record: dict) -> FitInputs:
    """Sort `record["inputs"]` (a fit's provenance) the way the fitter read them.

    The fitter's rule for a present input after the specification: no
    `dataset.json` plus `reduce-report.json` is a parent seed, no `dataset.json`
    plus `report.json` is an anchor, anything else is data. An ABSENT input is a
    seed when its prefix is a seed-minting tool's (`SEED_PREFIXES`) and refused
    otherwise, by name, because the residual cannot be rebuilt without it.

    `store` needs `exists(id)` and `get(id) -> path`.
    """
    inputs = list(record.get("inputs") or [])
    if not inputs:
        raise FitInputsError("the fit's provenance names no inputs; input 0 must be its "
                             "specification")
    data, seeds = [], []
    for index, artifact_id in enumerate(inputs[1:], start=1):
        if not store.exists(artifact_id):
            if artifact_id.split("-", 1)[0] in SEED_PREFIXES:
                seeds.append((artifact_id, ABSENT_SEED))
                continue
            raise FitInputsError(
                f"input {index} of the fit ({artifact_id}) is not in this store, and it is "
                "data, not a seed: the fit's residual cannot be rebuilt without it. Pull it "
                "into the store first.")
        directory = Path(store.get(artifact_id))
        if not (directory / "dataset.json").exists():
            if (directory / "reduce-report.json").exists():
                seeds.append((artifact_id, PARENT_SEED))
                continue
            if (directory / "report.json").exists():
                seeds.append((artifact_id, ANCHOR))
                continue
        data.append(artifact_id)
    if not data:
        raise FitInputsError("the fit's provenance names no data artifact after the "
                             "specification")
    return FitInputs(spec=inputs[0], data=tuple(data), seeds=tuple(seeds))
