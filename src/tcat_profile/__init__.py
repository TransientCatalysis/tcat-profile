"""tcat-profile: a profile-likelihood walk over a fit's constants, minted as an artifact.

    walk.py   the walk itself: the F-form threshold at the effective sample size, the
              certificate gate on every re-optimisation, `reference_moved` and
              `best_point`. No contract awareness; callable from a notebook.
    cli.py    the conforming `tcat-profile` command over it.
"""

__version__ = "0.2.0"
