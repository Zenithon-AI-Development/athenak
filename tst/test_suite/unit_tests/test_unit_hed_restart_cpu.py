"""
HED source tallies across a restart (#356) and seeding of late-arriving fuel (#355).

Builds src/pgen/unit_tests/hed_restart_test.cpp and runs the real driver on a static
cylinder of hot DT fuel (4 MeshBlocks) with <preheat>, <burn> (depletion on, the
dt_frac time-step limit binding) and <alpha> (diffusion, outflow wall) for 20 cycles,
writing a restart file every 10 cycles; then restarts from the cycle-10 file and runs
to cycle 20.  Before #356 the cumulative
tallies (preheat energy, neutron yield, burn energy and weights, alpha energy deposited)
were not in restart files, so the restarted run counted them from zero.

The inject leg runs cold fuel (nothing burns) with depletion on and a user source that
turns the fuel-free outer cells into fuel part way through.  Before #355 the species
were seeded once, on the first step, so that fuel never got species (and could never
burn); now it is seeded at the start of the next step.  The hot inject leg has no fuel
at t = 0 and injects at once: its yield must be positive (it was exactly 0).  The
legacy leg restarts a file written without HED blocks (so without the HED record) and
adds them with -i: the restart must accept it with the tallies at 0.

Oracle: Layer 2 -- self-consistency.  Restart leg: the restarted run must end in
exactly the state of the uninterrupted run (control run of the same binary): the
checksum line (time, cycle, dt, the nine tallies and the active-cell sums of energy,
alpha energy and the three species, 17 digits) must be equal as a string,
and the cycle-20 restart data must be byte-identical.  Every tally is positive and
the burn limit sets the time step, so each is exercised.  Layer 1 -- analytic for the
inject leg: every cell holds the closed-form seeded composition rho f x_s m_u/m_ion
(f the fuel-tracer fraction) to 1e-14, the injected cells included.  Layer-1 anchors
for the sources themselves: test_unit_hed_burn_cpu.py, test_unit_hed_alpha_cpu.py,
test_unit_hed_preheat_cpu.py.
"""

import os
import subprocess

import test_suite.testutils as testutils

NAME = "hed_restart_test"
INJECT = ["problem/mode=inject", "problem/p0=0.1", "preheat/energy=0.0",
          "problem/user_srcs=true", "problem/t_inject=0.03", "problem/r_inject=0.8",
          "burn/dt_frac=0.0"]
# hot: no fuel at t = 0 (r_fuel = 0), fuel injected from the first stage
INJECT_HOT = ["problem/mode=inject", "problem/inject_hot=true", "problem/r_fuel=0.0",
              "problem/user_srcs=true", "problem/t_inject=0.0", "problem/r_inject=0.5"]


def _src_dir():
    return os.path.join(testutils.unit_build_dir(NAME), "src")


def _read(tag):
    with open(os.path.join(_src_dir(), f"hed_restart_{tag}.txt")) as f:
        return f.read().strip()


def _rst_data(index):
    """Bytes of a restart file after the <par_end> parameter header (the header holds
    the command-line tag, which differs between the two legs)."""
    path = os.path.join(_src_dir(), "rst", f"{NAME}.{index:05d}.rst")
    with open(path, "rb") as f:
        raw = f.read()
    return raw[raw.index(b"<par_end>"):]


def _field(line, key):
    return float(line.split(f"{key}=")[1].split()[0])


def test_tallies_survive_restart():
    assert testutils.run_unit_test(NAME, args=["problem/tag=full"]), \
        "uninterrupted hed_restart_test run failed"
    full = _read("full")
    full_rst20 = _rst_data(2)
    rst = os.path.join(_src_dir(), "rst", f"{NAME}.00001.rst")
    assert os.path.exists(rst), f"mid-run restart file missing: {rst}"
    assert testutils.run_unit_test(NAME, args=["-r", rst, "problem/tag=restarted"]), \
        "restarted hed_restart_test run failed"
    restarted = _read("restarted")
    assert "ncycle=20" in full, full
    # every tally is exercised (a zero tally would make the comparison weak)
    for key in ("preheat", "yield", "edep", "w_ti", "w_p", "w_rho", "ndot", "edep_a",
                "eout_a"):
        assert _field(full, key) > 0.0, f"{key} is zero: weak comparison\n{full}"
    # the outflow tally is well above the round-off of its integral differences
    assert _field(full, "eout_a") > 1.0e-6 * _field(full, "edep_a"), full
    # the burn limit (dt_frac) sets the step, so NewTimeStep's species path is exercised
    assert _field(full, "dt") == _field(full, "dt_burn_rank0"), full
    assert restarted == full, (
        f"restart changed the tallies or state:\n {full}\n {restarted}")
    assert _rst_data(2) == full_rst20, "cycle-20 restart data differs after a restart"


def test_late_fuel_is_seeded():
    assert testutils.run_unit_test(NAME, args=INJECT), \
        "hed_restart_test inject leg failed (see test log)"


def test_late_fuel_burns():
    assert testutils.run_unit_test(NAME, args=INJECT_HOT), \
        "hed_restart_test hot inject leg failed (see test log)"


def test_restart_without_hed_record():
    plain = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                         "hed_restart_plain.athinput")
    assert testutils.run_unit_test(NAME, input_file=plain), "plain (no HED) run failed"
    rst = os.path.join(_src_dir(), "rst", "hed_restart_plain.00001.rst")
    assert os.path.exists(rst), f"plain restart file missing: {rst}"
    deck = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        f"{NAME}.athinput")
    proc = subprocess.run(["./athena", "-r", rst, "-i", deck, "problem/tag=legacy",
                           "job/basename=hed_restart_legacy"],
                          cwd=_src_dir(), capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"restart adding the HED blocks failed:\n{out[-3000:]}"
    assert "no HED tally record" in out, out[-3000:]
    line = _read("legacy")
    assert "ncycle=20" in line and _field(line, "yield") > 0.0, line
