"""
Pytest session hooks for the AthenaK test suite.

Emits the experiment-vs-simulation **scorecard** (issue [VA1]/#140, PRD #138) at the end
of a test session: as the MagLIF benchmarks compare their reduced observables against the
committed experimental ground truth, they record each verdict in
``test_suite.verification.scorecard``; here we render the accumulated table to the
terminal and write this run's table to ``verification/plots/scorecard.txt`` (gitignored:
a partial local run must not rewrite a tracked file; CI uploads it as the ``scorecard``
artifact and job summary). The committed full-run snapshot
``verification/scorecard.txt`` is rewritten only together with the ratchet (below). The
scorecard is empty (and nothing is emitted) for sessions that run no anchored benchmark
-- so this hook is inert for the upstream tiers.

The scorecard is also **ratcheted** (issue #228): with ``ATHENAK_SCORECARD_RATCHET=1``
(set by the full-CPU job in .github/workflows/heavy-ci.yml -- only a full run records
the complete row set), ``pytest_sessionfinish`` compares the session rows against the
committed expected-status file ``verification/scorecard_ratchet.json``. Any regression
(PASS->FAIL, FAIL->PENDING, a row disappearing -- including ALL rows disappearing -- or a
binding assertion softened) fails the session; improvements must update the ratchet file
in the same PR. ``ATHENAK_UPDATE_SCORECARD_RATCHET=1`` (its own switch, so recapturing
harness baselines never rewrites the ratchet) regenerates the ratchet and the committed
snapshot from a full run, printing every difference it accepts. An all-FAIL experimental
tier is thus visible and pinned -- it can no longer regress silently inside a green
session. The ratchet compares verdicts, not numbers (see scorecard_ratchet.py).
"""

import os

import pytest

import test_suite.verification.scorecard as scorecard
import test_suite.verification.scorecard_ratchet as ratchet

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# This run's table (gitignored, uploaded by CI).
_SCORECARD_PATH = os.path.join(_THIS_DIR, "verification", "plots", "scorecard.txt")
# The committed full-run snapshot, rewritten only in ratchet-update mode.
SCORECARD_SNAPSHOT_PATH = os.path.join(_THIS_DIR, "verification", "scorecard.txt")

RATCHET_ENV = "ATHENAK_SCORECARD_RATCHET"
RATCHET_UPDATE_ENV = "ATHENAK_UPDATE_SCORECARD_RATCHET"

# Ratchet violations found by pytest_sessionfinish, re-rendered in the terminal summary.
_RATCHET_VIOLATIONS = []


def pytest_sessionstart(session):
    """Start every session with an empty scorecard (run_test_suite.py may call
    pytest.main several times in one process: --cpu then --gpu)."""
    scorecard.reset()
    del _RATCHET_VIOLATIONS[:]


def pytest_sessionfinish(session, exitstatus=0):
    """Enforce (or regenerate) the committed scorecard ratchet at session end (#228)."""
    rows = scorecard.rows()
    if os.environ.get(RATCHET_UPDATE_ENV) == "1":
        if not rows:
            print("[scorecard-ratchet] no scorecard rows recorded: refusing to "
                  "regenerate the ratchet from an empty session")
            if getattr(session, "exitstatus", 0) == 0:
                session.exitstatus = 1
            return
        for v in ratchet.check(rows, ratchet.load()):
            print(f"[scorecard-ratchet] ACCEPTING {v.kind.upper()}: {v.message}")
        entries = ratchet.update_file(rows)
        scorecard.write(SCORECARD_SNAPSHOT_PATH)
        print(f"[scorecard-ratchet] regenerated {ratchet.RATCHET_PATH} "
              f"({len(entries)} entries) and {SCORECARD_SNAPSHOT_PATH} -- review the "
              f"ACCEPTING lines above, then commit both with the PR")
        return
    if os.environ.get(RATCHET_ENV) != "1":
        return
    expected = ratchet.load()
    if not rows and expected:
        violations = [ratchet.Violation(
            ratchet.REGRESSION,
            "no scorecard rows were recorded in this session, but the ratchet expects "
            f"{len(expected)} entries (were the recording tests deselected or skipped?)")]
    else:
        violations = ratchet.check(rows, expected)
    del _RATCHET_VIOLATIONS[:]
    _RATCHET_VIOLATIONS.extend(violations)
    if violations:
        for v in violations:
            print(f"[scorecard-ratchet] {v.kind.upper()}: {v.message}")
        print("[scorecard-ratchet] session scorecard does not match the committed "
              "scorecard_ratchet.json: fix regressions; ratchet improvements in the "
              f"same PR ({RATCHET_UPDATE_ENV}=1 on a full CPU run regenerates the file).")
        if getattr(session, "exitstatus", 0) == 0:
            session.exitstatus = 1


# ---------------------------------------------------------------------------------------
# CI tiering (#250): modules listed here are marked `heavy` at collection time and are
# EXCLUDED from the fast per-PR CI tier (`run_test_suite.py --fast` adds -m "not heavy");
# the weekly heavy-ci workflow runs the full suite (no filter), so they still run.
# Durations are from CI run 30278391756 (per-line log timestamps) -- keep them current
# when adding entries, and add any new test expected to exceed ~5 minutes of *simulation*
# time (build overhead does not count: that is fixed separately by the per-source
# PROBLEM defines, also #250). Guarded by test_suite/style/test_ci_tiers.py.
# ---------------------------------------------------------------------------------------
HEAVY_TEST_MODULES = {
    "test_verify_maglif_b1_tabulated_cpu.py": "~80 min: full faithful B1 implosion",
    "test_verify_maglif_b2_ellison_cpu.py": "~5 min: B2 multimode MRT implosion",
    "test_verify_multigroup_rad_hydro_cpu.py": "~4 min: multigroup rad-hydro battery",
    "test_verify_maglif_b1_rz_wedge_cpu.py": "~30 min: B1 phi-wedge vs (r,z) (#246)",
}


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "heavy: long-running simulation test; excluded from the fast per-PR CI tier, "
        "run by the weekly heavy-ci workflow (#250)",
    )


def pytest_collection_modifyitems(config, items):
    """Auto-apply the `heavy` marker to the modules listed in HEAVY_TEST_MODULES."""
    for item in items:
        if os.path.basename(str(item.fspath)) in HEAVY_TEST_MODULES:
            item.add_marker(pytest.mark.heavy)


def pytest_terminal_summary(terminalreporter, exitstatus=None, config=None):
    """Render the experiment-anchoring scorecard once, at end of session."""
    rows = scorecard.rows()
    if not rows:
        return
    table = scorecard.render()
    terminalreporter.write_sep("=", "experiment-anchoring scorecard (PRD #138)")
    terminalreporter.write_line(table)
    try:
        os.makedirs(os.path.dirname(_SCORECARD_PATH), exist_ok=True)
        scorecard.write(_SCORECARD_PATH)
        terminalreporter.write_line(f"(written to {_SCORECARD_PATH})")
    except OSError:
        pass
    if _RATCHET_VIOLATIONS:
        terminalreporter.write_sep("=", "scorecard ratchet violations (issue #228)")
        for v in _RATCHET_VIOLATIONS:
            terminalreporter.write_line(f"{v.kind.upper()}: {v.message}")
