"""The test that matters: does the installed command obey the contract?

Everything else in this suite tests the science. This tests the interface, and
it is the one a reviewer should look at first -- a tool that gets the science
right and the contract wrong corrupts a shared cache, and that failure is silent.
"""

from __future__ import annotations

import shutil

import pytest

pytestmark = pytest.mark.conformance

COMMAND = "tcat-profile"
DECLARED_AS = "tcat-profile"


@pytest.fixture(scope="module")
def report():
    if shutil.which(COMMAND) is None:
        pytest.skip(f"{COMMAND} is not installed; run `pip install -e .` first")
    from tcat_tool.conform import conform

    return conform(COMMAND, declared_as=DECLARED_AS)


def test_the_tool_conforms(report):
    assert report.ok, "\n" + report.render()


def test_stdout_carries_exactly_one_artifact_id(report):
    check = next(c for c in report.checks if "exactly one line" in c.rule)
    assert check.passed, check.detail


def test_ids_are_deterministic(report):
    check = next(c for c in report.checks if "deterministic" in c.rule)
    assert check.passed, check.detail


def test_a_changed_hashed_parameter_changes_the_id(report):
    check = next(c for c in report.checks if "changed hashed parameter" in c.rule)
    assert check.passed, check.detail


def test_dry_run_does_no_work(report):
    check = next(c for c in report.checks if "commits no artifact" in c.rule)
    assert check.passed, check.detail


def test_the_declaration_we_implement_exists():
    from tcat_tool.declare import tool

    assert tool(DECLARED_AS)["name"] == DECLARED_AS


def test_our_hashed_parameters_match_the_declaration():
    """The hub says which parameters are hashed; this tool folds in exactly
    those, each when given at a non-default value (a dry run needs none)."""
    from tcat_tool.declare import hashed_parameters

    from tcat_profile.cli import PROFILE

    declared = set(hashed_parameters(DECLARED_AS))
    parser = PROFILE.build_parser()
    args = parser.parse_args(["--in", "fit-x-2026-01-01-abcdef", "--constants", "k2,k1",
                              "--run", "r1", "--level", "0.9", "--refine-decades", "0.02",
                              "--restarts", "3", "--dry-run"])
    implemented = set(PROFILE.hashed_parameters(args, {}))
    assert declared == implemented, (declared, implemented)


def test_a_default_and_an_omitted_parameter_are_one_computation():
    from tcat_profile.cli import PROFILE

    parser = PROFILE.build_parser()
    bare = PROFILE.hashed_parameters(parser.parse_args(["--in", "fit-x-2026-01-01-abcdef"]), {})
    explicit = PROFILE.hashed_parameters(parser.parse_args(
        ["--in", "fit-x-2026-01-01-abcdef", "--level", "0.95", "--refine-decades", "0.01",
         "--restarts", "2"]), {})
    assert bare == explicit == {}
    ordered = PROFILE.hashed_parameters(parser.parse_args(
        ["--in", "fit-x-2026-01-01-abcdef", "--constants", "k2, k1"]), {})
    assert ordered == {"constants": "k1,k2"}, "the walked set is a set"

