"""
Multi-rank (MPI) check of the HED burn + alpha transport (#239/#240).

Builds src/pgen/unit_tests/hed_alpha_test.cpp with -D Athena_ENABLE_MPI=ON and runs it
under ``mpirun -np 4`` with FOUR MeshBlocks, one per rank:

  * cosine leg: the alpha diffusion's RKL2 ghost exchange crosses ranks; the pgen checks
    the closed-box identity sum(IEN + E_a)dV = const on the global sums; the history
    column E_alpha (rank-reduced in HEDSources::AppendBurnHistory) must follow the exact
    mean decay A V e^{-t/tau}, and the global cos-mode amplitude the discrete-eigenvalue
    decay;
  * DT burn + alpha leg (cylindrical): the neutron yield and the burn-weighted T_i
    (nonlinear, MPI_Allreduce'd) must match the burn-only 0-D ODE as on one rank.

  * #349 outflow leg: the uniform slab with Marshak walls (test_unit_hed_alpha_cpu
    test_outflow_slab, weak coupling) on 4 ranks: the eout_a history column (reduced
    over ranks with E_alpha/edep_a) closes the budget and follows the Robin wall loss.

Oracle: Layer 1 -- analytic.  Exact mean decay of the manufactured mode; the independent
0-D burn ODE of test_unit_hed_burn_cpu.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import math
import os

import numpy as np

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_hed_alpha_cpu as alpha
from test_suite.unit_tests import test_unit_hed_burn_cpu as burn

NAME = "hed_alpha_test"
NRANKS = 4


def _build_and_run(args, input_file=None):
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    if input_file is None:
        input_file = os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    hst = os.path.join(build_dir, "src", f"{NAME}.user.hst")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", f"PROBLEM=unit_tests/{NAME}",
             "-B", build_dir]), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        if os.path.exists(hst):
            os.remove(hst)
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file] + args
        ), f"{NAME} failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)
    with open(hst) as fh:
        lines = fh.readlines()
    names = [c.split("=")[1] for c in
             [ln for ln in lines if ln.startswith("#")][-1].strip("# \n").split()]
    data = np.loadtxt([ln for ln in lines if not ln.startswith("#")], ndmin=2)
    return {nm: data[:, k] for k, nm in enumerate(names)}


def test_alpha_cos_mpi():
    """Cosine leg on 4 ranks: the global mode amplitude follows the discrete-eigenvalue
    decay (a broken cross-rank exchange would distort it), E_alpha the exact mean."""
    h = _build_and_run(["meshblock/nx1=16"])
    vol = 1.0 * 0.5 * 1.0
    expect = 1.0 * vol * np.exp(-h["time"] / 0.4)
    rel = np.max(np.abs(h["E_alpha"] / expect - 1.0))
    assert rel < 1e-12, f"E_alpha history off the exact mean decay by {rel:.2e}"
    modes = os.path.join(testutils.unit_build_dir(NAME + "_mpi"), "src",
                         "hed_alpha_modes.txt")
    _, amp = np.loadtxt(modes)
    t, d, tau, nx = 0.5, 0.05, 0.4, 64
    k, dx = 2.0 * math.pi, 1.0 / nx
    lam_h = d * (2.0 - 2.0 * math.cos(k * dx)) / dx**2
    assert abs(amp / (0.5 * math.exp(-(lam_h + 1 / tau) * t)) - 1.0) < 1e-4, (
        "cos mode on 4 ranks off the discrete-eigenvalue decay"
    )


def test_burn_alpha_mpi():
    """DT burn + instantaneous alpha deposition on 4 ranks vs the burn-only ODE."""
    xd, p0, tlim = 0.5, 30.0, 0.05
    kfac = burn.P_U * burn.ion_mass(xd) / (burn.RHO_U * burn.KEV)
    h = _build_and_run([
        "units/length_cgs=0.01", "units/density_cgs=1.0", "units/velocity_cgs=1.0e7",
        "coord/system=cylindrical", "mesh/ix1_bc=axis", "mesh/ox1_bc=reflect",
        "mesh/nx1=16", "meshblock/nx1=4", f"burn/ideal_t_kev={kfac!r}",
        "alpha/tau=1.0e-7", "alpha/diff_model=none", "problem/rho0=1.0",
        f"problem/p0={p0}", "problem/profile=uniform", "problem/a_mean=0.0",
        f"time/tlim={tlim}", "time/dt_max=0.0", "time/cfl_number=0.05",
        f"output1/dt={tlim / 10}"])
    ref, _ = burn.oracle(xd, 1.0, p0, 0.0, 0.0, 1.0, tlim, h["time"])
    for c, k in (("yield_n", 0), ("edep_tn", 2), ("bw_Ti", 3)):
        rel = np.max(np.abs(h[c][1:] / ref[1:, k] - 1.0))
        assert rel < 2e-3, f"{c} off the burn ODE by {rel:.2e} on {NRANKS} ranks"
    assert math.isfinite(h["bw_p"][-1]) and abs(h["bw_rho"][-1] - 1.0) < 1e-12


def test_alpha_amr_mpi(tmp_path):
    """#293: the cosine leg on a dynamic mesh over 4 ranks: refining the central blocks
    adds MeshBlocks to ranks mid-run (the alpha work arrays and exchange buffers must
    cover them); the pgen checks the global closed-box identity and that the mesh
    refined, and the global mean must still decay exactly as A e^{-t/tau}."""
    from test_suite.unit_tests import test_unit_hed_alpha_cpu as alpha
    deck = alpha.refined_deck(tmp_path, alpha.AMR_BLOCKS, "alpha_amr_mpi.athinput")
    h = _build_and_run(["meshblock/nx1=16", "problem/amr_until=20"], input_file=deck)
    vol = 1.0 * 0.5 * 1.0
    expect = 1.0 * vol * np.exp(-h["time"] / 0.4)
    rel = np.max(np.abs(h["E_alpha"] / expect - 1.0))
    assert rel < 1e-12, f"AMR E_alpha history off the exact mean decay by {rel:.2e}"


def test_alpha_outflow_mpi():
    """#349: outflow walls on 4 ranks: eout_a closes the budget, follows the Robin loss
    (the serial weak-coupling leg's gate, 1e-3 of E_alpha(0))."""
    d, t = 5.0, 0.2
    h = _build_and_run([
        "units/velocity_cgs=1.0e9", "problem/profile=uniform", f"alpha/diff_coef={d}",
        "alpha/tau=1.0e30", "alpha/flux_limit=false", "mesh/ix1_bc=outflow",
        "mesh/ox1_bc=outflow", "mesh/nx1=64", "meshblock/nx1=16", f"time/tlim={t}",
        "time/dt_max=0.002", "alpha/boundary=outflow"])
    alpha.check_eout_history(h, alpha.V_ALPHA / 1.0e9, d, 1e-3)
