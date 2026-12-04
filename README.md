# tcat-profile

The `tcat-profile` tool of the [tool standard](https://github.com/TransientCatalysis/tcat-tool-standard):
a profile-likelihood walk over one run of a per-temperature fit, minted as an artifact.

A linearised interval describes the curvature at the optimum. A profile walks the
objective itself: pin a constant at a series of values, re-optimise every other one at
each, and find where the residual crosses the threshold. It is the sufficient check on a
fit's intervals, and it costs minutes to hours. Minted, it is content-addressed like a
fit, so the same fit, run and settings give the same id, and a published walk is a cache
hit after a pull rather than an hour of compute on every machine.

```bash
tcat-profile --in <fit id> --run <run label> --constants k_1,k_2 --store <store>
```

## What it guarantees

- **The fit's own objective.** The fit's provenance names its specification, data and
  settings (window, time step, censoring, solver). The walk rebuilds that residual and
  refuses unless it reproduces the RSS the fit reported.
- **The fit's held set.** A constant the fit held (`pinned`; the shared scale on every run
  but the one it was fitted on) is held here, not walked, and charged no degree of freedom.
- **A threshold that is not too tight.** The F-form at the effective sample size n/tau:
  sigma is estimated and the residuals are autocorrelated, and without both corrections a
  profile reads several times too tight.
- **Only solutions.** Every re-optimisation is gated on the integrator's certificate, as a
  fit's multistarts are; an unconverged trajectory can fit better than any solution.
- **Bounds that err wide, never narrow.** Each crossing is bisected from the same starts the
  walk used (the re-optimised points at the bracket's two ends, and the optimum). A bisection
  point that no start can re-optimise stops the bisection, and the bound is reported at the
  bracket's outer edge.
- **A reason for every missing bound.** Per walked constant and side, `ended_because` is one
  of `crossed`, `crossed-at-bracket-edge`, `no-crossing` (the walk ran its budget below the
  threshold), `left-the-box` (the next pin was outside the parameter's bounds),
  `unintegrable` (no start re-optimised at the next pin) or `early-break` (the walk stopped
  above the threshold against the fit's residual, but no bracket exists against the lower
  reference it found). Only `no-crossing` is evidence that the profile is flat.
- **Seeds are not data.** A fit seeded from an anchor, a profile's best point or a reduction
  rung's `parent-seed.json` is rebuilt without the seed, and a seed missing from the store is
  skipped (a seed is recorded, not needed); missing DATA is refused by name.

## What it writes

| file | |
|---|---|
| `ensemble.json` | method `profile_likelihood`, approximation `profiled`. A profile carries bounds, not samples: per walked constant the lower and upper crossing and its state, *two-sided*, *one-sided* or *no crossing*, under `identifiability`, with the missing side's reason in parentheses and `ended_because` beside it |
| `profile-report.json` | the walk itself: every pin and its residual ratio, the threshold, `reference_moved`, `best_point`, `ended_because` |
| `report.json` | the best point in the shape `tcat-fit` reads as an anchor |

A walk that finds a lower residual than the fit (`reference_moved > 0`) is saying the fit
is not at its optimum. The response is a refit from the best point:
`tcat-fit --in <spec> --in <data> --in <this profile>`. That anchor is a seed, recorded and
not audited against a lockfile (contract 0.4.0).

Refuses joint and axial fits by name, and any `--param` other than `constants`, `run`,
`level` and `refine_decades`.

## Install and test

```bash
pip install -e ".[dev]"            # with tcat-tool-standard, tcat-kinetics, tcat-fit installed first
pytest -q
tcat-conform tcat-profile --as tcat-profile
```

MIT licence for the code, CC-BY-4.0 for the documentation.
