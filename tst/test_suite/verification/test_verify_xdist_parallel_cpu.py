"""
Red-first component tests for running the suite under pytest-xdist (issue #275, #252).

``run_test_suite.py --cpu --fast -n 4`` runs the CPU fast tier in four worker processes.
Two things break if the workers share state, and this module pins both:

* **isolation** -- every test used to run ``./athena`` from the one shared cwd
  ``tst/build/src`` (``cleanup()`` deletes ``*.dat`` and ``tab/`` there) and many tests
  build and run in the one shared ``tst/build_pgen/maglif``.  Two workers running two
  maglif tests at the same time overwrote each other's outputs.  Now each worker runs from
  ``tst/build/src__gwN`` and builds into ``build_pgen/<problem>__gwN`` /
  ``build_unit/<name>__gwN`` (``testutils.per_worker``).  The test starts a real
  ``pytest -n 2`` run of two probe files that run AT THE SAME TIME (a file barrier makes
  each wait for the other) and write a file with the same name, but their own content,
  into their cwd and their ``pgen_run_dir("maglif")``; each then reads its file back.
  With shared dirs one of the two reads the other's content (red); with per-worker dirs
  both read their own (green).
* **the #228 scorecard ratchet** -- scorecard rows are recorded in the worker processes,
  so the controller's registry stayed empty and the ratchet reported "no scorecard rows"
  as a regression on every parallel run.  Now the workers send their rows to the
  controller, which merges them before the ratchet runs.  The test runs the same two
  probe files serially and with ``-n 2`` against a temporary ratchet file, once with a
  ratchet that matches and once with one that the rows regress; the exit status and the
  violation lines must be the same in both modes.

The inner runs get a unique ``ATHENAK_WORKER_TAG`` (their workers are also called gw0,
gw1, so without the tag they would share the dirs of an outer xdist run's workers) and an
environment without the ``ATHENAK_*`` ratchet switches; their probe conftest points the
ratchet and the scorecard snapshot at temporary files.

The inner runs are plain pytest sub-processes on tiny probe files (no simulation, a few
seconds).  They use the real ``tst/test_suite/conftest.py`` hooks and ``testutils``.

Oracle: n/a -- infrastructure.  The oracle for isolation is the content each probe wrote
itself; the oracle for the ratchet is the serial run of the same probes (the behaviour
#228 already pins in test_verify_scorecard_ratchet_cpu.py).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import textwrap
import uuid

import pytest

import test_suite.testutils as testutils


def _need_xdist():
    pytest.importorskip("xdist")


_TST_DIR = os.path.realpath(os.path.join(testutils._repo_root(), "tst"))

# conftest for the probe dir: re-export the real suite hooks, and point the ratchet at a
# temporary file (the committed scorecard_ratchet.json must never be read or written).
_PROBE_CONFTEST = '''
import os
import test_suite.verification.scorecard_ratchet as ratchet
ratchet.RATCHET_PATH = os.environ["PROBE_RATCHET_PATH"]
import test_suite.conftest as suite_conftest  # noqa: E402
# never touch the committed snapshot or the session's scorecard artifact
suite_conftest.SCORECARD_SNAPSHOT_PATH = os.environ["PROBE_RATCHET_PATH"] + ".snap.txt"
suite_conftest._SCORECARD_PATH = os.environ["PROBE_RATCHET_PATH"] + ".table.txt"
globals().update({name: getattr(suite_conftest, name)
                  for name in dir(suite_conftest) if name.startswith("pytest_")})
'''

# One probe file per "maglif test".  Each writes a same-named file with its own token into
# its cwd (the suite run dir) and into its pgen run dir, waits until the other probe has
# done the same (so the two really overlap), then reads both files back.
_PROBE_ISOLATION = '''
import os
import time
import test_suite.testutils as testutils

def test_probe():
    me, other = "{me}", "{other}"
    barrier = os.environ["PROBE_BARRIER"]
    token = me + ":" + str(os.getpid())
    pgen = testutils.pgen_run_dir("maglif")
    os.makedirs(pgen, exist_ok=True)
    targets = [os.path.join(os.getcwd(), "xdist_probe.txt"),
               os.path.join(pgen, "xdist_probe.txt")]
    for path in targets:
        with open(path, "w") as f:
            f.write(token)
    open(os.path.join(barrier, me), "w").close()
    t0 = time.time()
    while not os.path.exists(os.path.join(barrier, other)):
        assert time.time() - t0 < 120, "the other probe never ran concurrently"
        time.sleep(0.05)
    time.sleep(0.5)
    with open(os.path.join(barrier, me + ".dirs"), "w") as f:
        f.write(os.getcwd() + "\\n" + pgen)
    for path in targets:
        with open(path) as f:
            got = f.read()
        assert got == token, f"{{path}} was clobbered: wrote {{token}}, read {{got}}"
'''

# numpy scalars, as the real benchmarks record (execnet cannot ship them raw)
_PROBE_SCORECARD = '''
import numpy as np
import test_suite.verification.scorecard as scorecard

def test_probe():
    scorecard.record("{bench}", "obs_{bench}", np.float64(1.0), np.float64(1.0),
                     np.float64(0.1), "mm", "{verdict}", binding={binding})
'''


def _inner_env(extra):
    env = dict(os.environ)
    for key in [k for k in env if k.startswith("PYTEST_XDIST")]:
        del env[key]           # the inner controller is not a worker of an outer run
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD"):
        env.pop(key, None)
    for key in [k for k in env if k.startswith("ATHENAK_")]:
        del env[key]           # e.g. the heavy-ci ATHENAK_SCORECARD_RATCHET=1
    env.update(extra)
    # inner workers are also gw0/gw1: keep their dirs apart from an outer run's workers
    # and from any other nested run (a unique tag per call)
    assert "ATHENAK_WORKER_TAG" in env, "pass a probe tag"
    env["PYTHONPATH"] = _TST_DIR + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_inner(probe_dir, workers, env):
    """Run pytest on the probe dir from tst/ (as run_test_suite.py does)."""
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", probe_dir]
    if workers:
        cmd += ["-n", str(workers), "--dist", "loadfile"]
    proc = subprocess.run(cmd, cwd=_TST_DIR, env=env, capture_output=True, text=True,
                          timeout=600)
    return proc.returncode, proc.stdout + proc.stderr


@pytest.fixture
def probe_tag():
    """A worker-dir tag unique to this test (ATHENAK_WORKER_TAG)."""
    return f"xdistprobe{uuid.uuid4().hex[:8]}"


@pytest.fixture
def probe_dir(probe_tag):
    """A fresh probe-test dir under tst/ (so ``test_suite`` imports resolve)."""
    _need_xdist()
    path = os.path.join(_TST_DIR, f"_xdist_probe_{uuid.uuid4().hex[:8]}")
    os.makedirs(path)
    with open(os.path.join(path, "conftest.py"), "w") as f:
        f.write(_PROBE_CONFTEST)
    yield path
    shutil.rmtree(path, ignore_errors=True)
    # the inner workers' run dirs (ATHENAK_WORKER_TAG keeps them probe-only)
    for d in glob.glob(os.path.join(_TST_DIR, "build*", f"*__{probe_tag}*")):
        shutil.rmtree(d, ignore_errors=True)


def test_two_workers_do_not_clobber_each_other(probe_dir, probe_tag, tmp_path):
    """Two concurrent maglif-style tests keep their own cwd and pgen outputs (#275)."""
    for me, other in (("a", "b"), ("b", "a")):
        with open(os.path.join(probe_dir, f"test_probe_{me}_cpu.py"), "w") as f:
            f.write(textwrap.dedent(_PROBE_ISOLATION.format(me=me, other=other)))
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    env = _inner_env({"PROBE_BARRIER": str(barrier),
                      "PROBE_RATCHET_PATH": str(tmp_path / "unused.json"),
                      "ATHENAK_WORKER_TAG": probe_tag})
    created = []
    try:
        code, out = _run_inner(probe_dir, 2, env)
        dirs = {}
        for me in ("a", "b"):
            marker = barrier / f"{me}.dirs"
            if marker.exists():
                dirs[me] = marker.read_text().splitlines()
                created += dirs[me]
        assert code == 0, f"concurrent probes clobbered each other:\n{out}"
        assert dirs["a"][0] != dirs["b"][0], "both workers ran in the same cwd"
        assert dirs["a"][1] != dirs["b"][1], "both workers share build_pgen/maglif"
        build_root = os.path.join(_TST_DIR, "build")
        for me in ("a", "b"):
            cwd = dirs[me][0]
            # same depth as tst/build/src: the relative inputs link still resolves
            assert os.path.dirname(os.path.realpath(cwd)) == build_root, cwd
            assert f"__{probe_tag}" in cwd, cwd
            assert os.path.realpath(os.path.join(cwd, "inputs")) == \
                os.path.realpath(os.path.join(_TST_DIR, "inputs"))
    finally:
        # Remove the probe files and the probe-only (ATHENAK_WORKER_TAG) dirs.
        for path in created:
            target = os.path.join(path, "xdist_probe.txt")
            if os.path.isfile(target):
                os.remove(target)
        for path in created:
            for d in (path, os.path.dirname(path)):
                if f"__{probe_tag}" in os.path.basename(d):
                    shutil.rmtree(d, ignore_errors=True)


def _write_scorecard_probes(probe_dir):
    probes = (("XA", "PASS", True), ("XB", "FAIL", False))
    for bench, verdict, binding in probes:
        with open(os.path.join(probe_dir, f"test_probe_{bench.lower()}_cpu.py"),
                  "w") as f:
            f.write(textwrap.dedent(_PROBE_SCORECARD.format(
                bench=bench, verdict=verdict, binding=binding)))


def _ratchet_lines(out):
    """The ratchet's verdict lines for the probe rows (and the empty-session line)."""
    keep = []
    for line in out.splitlines():
        probe = line.startswith("[scorecard-ratchet]") and ("[XA]" in line
                                                            or "[XB]" in line)
        if probe or "no scorecard rows were recorded" in line:
            keep.append(line.strip())
    return sorted(set(keep))


@pytest.mark.parametrize("case", ["match", "regress"])
def test_ratchet_same_verdict_serial_and_parallel(probe_dir, probe_tag, tmp_path, case):
    """The #228 ratchet gives the serial verdict under -n 2 (rows merged from workers)."""
    _write_scorecard_probes(probe_dir)
    expected = [
        {"benchmark": "XA", "observable": "obs_XA", "verdict": "PASS",
         "binding": True, "count": 1},
        {"benchmark": "XB", "observable": "obs_XB",
         "verdict": "FAIL" if case == "match" else "PASS",   # regress: PASS -> FAIL
         "binding": False, "count": 1},
    ]
    ratchet_path = tmp_path / "ratchet.json"
    ratchet_path.write_text(json.dumps({"rows": expected}))
    env = _inner_env({"PROBE_RATCHET_PATH": str(ratchet_path),
                      "ATHENAK_SCORECARD_RATCHET": "1",
                      "ATHENAK_WORKER_TAG": probe_tag})
    code_s, out_s = _run_inner(probe_dir, 0, env)
    code_p, out_p = _run_inner(probe_dir, 2, env)
    assert (code_s == 0) == (case == "match"), f"serial verdict wrong:\n{out_s}"
    assert code_p == code_s, (
        f"-n 2 exit {code_p} != serial exit {code_s}\nserial:\n{out_s}\n"
        f"parallel:\n{out_p}")
    assert _ratchet_lines(out_p) == _ratchet_lines(out_s), (
        f"ratchet messages differ\nserial:\n{out_s}\nparallel:\n{out_p}")
    assert "no scorecard rows were recorded" not in out_p


def test_no_hardcoded_shared_build_dirs():
    """Tests reach build/run dirs through testutils (per-worker), never by a literal path:
    a literal "build_pgen"/"build_unit" join would be shared by every xdist worker."""
    suite = os.path.join(_TST_DIR, "test_suite")
    offenders = []
    for root, _, files in os.walk(suite):
        for name in files:
            if not name.endswith(".py") or name in ("testutils.py",
                                                    os.path.basename(__file__)):
                continue
            path = os.path.join(root, name)
            with open(path, errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    code = line.split("#", 1)[0]
                    if '"build_pgen"' in code or '"build_unit"' in code:
                        offenders.append(f"{path}:{lineno}: {line.strip()}")
    assert not offenders, (
        "use testutils.pgen_build_dir()/unit_build_dir() (#275):\n"
        + "\n".join(offenders))
