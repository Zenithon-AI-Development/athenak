"""
Backward-Euler grey FLD (``<mhd> fld_implicit``) through the production MHD wiring
(#330 stage 4, ADR-0001 addendum).

``MHD::AdvanceFLD`` advances the radiation energy ``erad`` either by the RKL2 super-step
(default) or, with ``mhd/fld_implicit = true``, by ``parabolic::ImplicitSplitStep``:
a backward-Euler step solved by Krylov + multigrid with Picard (at most 20 passes, stop
at a change <= max(picard_tol, 20 tol_eff) S) and the round-off tolerance floor; the runs
here must converge Picard, without halvings and with tol_raised = 0.  The pgens below
call exactly that branch on the solver MHD built.

(a) Analytic Marshak wave (src/pgen/unit_tests/fld_marshak_multiblock_test.cpp, four
    MeshBlocks): the pgen's own checks (L-inf < 5e-2 and L1 < 1e-2 of the contrast against
    the erfc wave, transport across the block faces, insulated conservation to 1e-10)
    pass with the implicit step at dt = 170 dt_exp, and the L1 error falls at first
    order in dt over n_super = 20, 40, 80 (backward Euler; the observed order must lie in
    [0.5, 1.5], the midpoints to the neighbouring integer orders 0 and 2).
(b) The same on the static-SMR deck (fine/coarse faces crossed by the wave).
(c) Dynamic AMR (src/pgen/unit_tests/grey_resb_regrid_test.cpp): the driver runs with
    the implicit step while the mesh refines and de-refines; the volume-weighted erad
    total is conserved at every AMR check (5e-9) and the solver did solve after the
    regrids (it rebuilds on MeshRefinement::mesh_generation).

Oracle: Layer 1 -- analytic.
In the optically thick limit grey FLD is linear diffusion with D = c/(3 chi); the
cold-slab half-space solution is E(x,t) = e_floor + (e_source - e_floor)
erfc((x - x1min)/(2 sqrt(D t))) (closed form).  Backward Euler is first order in time
(Hairer & Wanner 1996, Solving ODEs II, sec. IV.3).  Conservation under a conservative
regrid and an insulated flux-form update is exact to round-off.

Auto-collected by run_test_suite.py (module name contains ``_cpu``).
"""

# Modules
import math
import os
import re
import subprocess

import test_suite.testutils as testutils

MARSHAK = "fld_marshak_multiblock_test"
REGRID = "grey_resb_regrid_test"
DECKS = os.path.join(testutils._repo_root(), "inputs", "unit_tests")
DECK_UNI = os.path.join(DECKS, MARSHAK + ".athinput")
DECK_SMR = os.path.join(DECKS, "fld_marshak_amr_test.athinput")
DECK_REGRID = os.path.join(DECKS, REGRID + ".athinput")
IMPLICIT = ["mhd/fld_implicit=true"]


def build(name, suffix, flags=None):
    """Configure + build pgen ``name`` in its own dir; return the run directory."""
    build_dir = testutils.unit_build_dir(name + suffix)
    cwd = os.getcwd()
    try:
        os.chdir(testutils._repo_root())
        assert testutils.run_command(
            ["cmake"] + (flags or []) + ["-D", f"PROBLEM=unit_tests/{name}", "-B",
                                         build_dir]
        ), "cmake failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "build failed"
    finally:
        os.chdir(cwd)
    return os.path.join(build_dir, "src")


def run(run_dir, deck, args, mpi_ranks=0):
    """Run the pgen; assert its checks passed; return the key=value of its ### lines."""
    cmd = ["./athena", "-i", deck] + args
    if mpi_ranks > 0:
        cmd = ["mpirun", "-np", str(mpi_ranks)] + cmd
    res = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True)
    print(" ".join(cmd[-len(args) - 2:]))
    vals = {}
    for line in res.stdout.splitlines():
        if line.startswith("###") or "TEST" in line or "WARNING" in line:
            print("  " + line)
        if line.startswith("### "):
            for k, v in re.findall(r"([\w/]+)=(\S+)", line):
                try:
                    vals[k] = float(v)
                except ValueError:
                    vals[k] = v
    assert res.returncode == 0, \
        f"{deck} {args}: a pgen check failed\n{res.stdout[-2000:]}"
    return vals


def check_counters(v):
    """The implicit runs here must solve at the requested tolerance, without halving and
    with converged Picard: the stated solver bounds assume exactly that."""
    assert v.get("total_iters", 0) > 0, "the implicit step did not run"
    assert v["halvings"] == 0, "a step needed halving"
    assert v["picard_unconverged"] == 0, "Picard did not converge"
    assert v["tol_raised"] == 0, "the round-off floor raised the tolerance"


def marshak_implicit(run_dir, mpi_ranks=0):
    """(a) and (b); returns the uniform-mesh L1 errors for n_super 20, 40, 80 and each
    run's Picard stopping tolerance."""
    l1, ptol = [], []
    for n in (20, 40, 80):
        v = run(run_dir, DECK_UNI, IMPLICIT + [f"problem/n_super={n}"], mpi_ranks)
        check_counters(v)
        assert v["dt_over_dtexp"] > 20.0, "the test step is not beyond the explicit limit"
        l1.append(v["l1/contrast"])
        ptol.append(v["picard_tol"])
    for a, b in zip(l1, l1[1:]):
        p = math.log2(a/b)
        print(f"Marshak L1 {a:.4e} -> {b:.4e}: order {p:.2f}")
        assert 0.5 <= p <= 1.5, f"backward-Euler order {p:.2f} is not first"
    v = run(run_dir, DECK_SMR, IMPLICIT, mpi_ranks)
    assert v["multilevel"] == 1
    check_counters(v)
    return l1, ptol


def regrid_implicit(run_dir, mpi_ranks=0):
    """(c)"""
    v = run(run_dir, DECK_REGRID, IMPLICIT, mpi_ranks)
    assert v["peak_nmb"] > v["root_nmb"] and v["total_iters"] > 0
    assert v["halvings"] == 0 and v["picard_unconverged"] == 0
    assert v["tol_raised"] == 0, "the round-off floor raised the tolerance"
    return v


def test_fld_implicit_marshak():
    marshak_implicit(build(MARSHAK, "_imp"))
    regrid_implicit(build(REGRID, "_imp"))
