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

import test_suite.testutils as testutils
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


# ---------------------------------------------------------------------------------------
# pytest-xdist (#275).  ``pytest -n N`` runs tests in N worker processes.  Each worker
# runs from its own run dir and builds into its own pgen/unit dirs (testutils.per_worker),
# and the scorecard rows each worker records -- in its own process, so the controller's
# registry would otherwise stay EMPTY and the #228 ratchet would read that as "every row
# disappeared" -- travel to the controller in the worker's ``workeroutput`` and are merged
# there before the controller's pytest_sessionfinish runs the ratchet once over the full
# set.  Workers never run the ratchet themselves (each holds only a slice of the rows).
# ---------------------------------------------------------------------------------------
_WORKER_ROWS_KEY = "athenak_scorecard_rows"


def _is_xdist_worker(config):
    return hasattr(config, "workerinput")


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Controller side: merge one finished worker's scorecard rows (#275)."""
    payload = getattr(node, "workeroutput", None) or {}
    # pop: xdist can report one node down twice (e.g. after a KeyboardInterrupt)
    rows = payload.pop(_WORKER_ROWS_KEY, None) or []
    scorecard.extend(scorecard.ScorecardRow.from_dict(d) for d in rows)


def _sort_merged_rows():
    """Order merged rows on every field: workers finish in any order, and a fully keyed
    sort keeps the rendered table independent of scheduling.  check() is
    order-insensitive and update_file() writes its own order, so the ratchet verdict
    and the ratchet file do not depend on it.  The committed snapshot
    (verification/scorecard.txt) is in serial recording order, so regenerate it with a
    serial run."""
    scorecard.set_rows(sorted(scorecard.rows(), key=lambda r: (
        r.benchmark, r.observable, r.verdict, bool(r.binding), str(r.sim),
        str(r.note))))


def pytest_sessionstart(session):
    """Start every session with an empty scorecard (run_test_suite.py may call
    pytest.main several times in one process: --cpu then --gpu)."""
    scorecard.reset()
    del _RATCHET_VIOLATIONS[:]


def pytest_sessionfinish(session, exitstatus=0):
    """Enforce (or regenerate) the committed scorecard ratchet at session end (#228)."""
    cfg = getattr(session, "config", None)
    if cfg is not None and _is_xdist_worker(cfg):
        # #275: hand this worker's rows to the controller; the ratchet runs there.
        # (A crashed worker sends no workeroutput: its rows are then missing and the
        # ratchet reports them as disappeared, on top of the crash itself.)
        cfg.workeroutput[_WORKER_ROWS_KEY] = [r.to_dict() for r in scorecard.rows()]
        return
    if cfg is not None and getattr(cfg.option, "numprocesses", None):
        _sort_merged_rows()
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
    "test_verify_multigroup_front_mol_cpu.py":
        "~15 min: multigroup front dt ladder vs the MOL oracle (#256)",
    "test_verify_maglif_b1_rz_wedge_cpu.py": "~30 min: B1 phi-wedge vs (r,z) (#246)",
}


def pytest_configure(config):
    if _is_xdist_worker(config):
        testutils.enter_worker_run_dir()   # #275: per-worker cwd (tst/build/src__gwN)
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
    if config is not None and _is_xdist_worker(config):
        return   # #275: a worker holds only a slice; the controller renders the merge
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
