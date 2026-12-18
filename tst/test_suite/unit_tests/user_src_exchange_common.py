"""
Shared driver for the user source-hook contract tests (test_unit_user_src_exchange_*).

The pgen src/pgen/unit_tests/user_src_exchange_test.cpp drives a periodic 2-D flow with
a body force applied by the user source hook (<problem> user_srcs).  Contract: the hook
runs once per explicit RK stage, after the RK updates of every module in the task list
and before the stage's conserved-variable boundary exchange.  Two oracles:

1. Momentum budget (Layer 1, analytic; asserted inside the pgen).  With only a uniform
   force g0 (grav = 0), mass is conserved and the periodic flux divergence sums to zero,
   so the total x-momentum (summed over the fluids) changes by exactly
       P_x(T) - P_x(0) = g0 * M * T,
   because the stage weights of the explicit RK/ImEx schemes sum to one.  A hook called
   twice per stage after the RK updates gives 2; a call placed before an RK update that
   rescales u0 (gam0 < 1) is partly wiped (rk2: it contributes 0.25).  On main the
   radiation + fluid lists give 1.25 and the ion-neutral list 1.875 (RED); the
   fixed lists give 1 to 4e-14.

2. Decomposition invariance (Layer 2, self-consistency; asserted here).  On a uniform
   periodic mesh the discrete solution does not depend on how the mesh is cut into
   MeshBlocks, so the 4- and 16-block fingerprints (per conserved variable: four
   weighted volume integrals, int |u| dV, max, min) must equal the 1-block one.  This
   catches a hook placed after the exchange (stale ghost zones): measured 5e-3 when the
   MHD task list is reordered that way (RED), 1e-15 otherwise.  Anchor: oracle 1.

Gate.  Both comparisons use N_cell * N_update * eps (eps = IEEE double unit roundoff,
N_update = ncycle * nstages from the run): an engineering round-off bound of one unit
roundoff per cell per stage update.  It is not a rigorous forward-error bound for a
nonlinear solve (Higham 2002, "Accuracy and Stability of Numerical Algorithms", 2nd
ed., ch. 4 bounds only the summations), but it sits ~1e4 above the measured
differences (~1e-15) and ~1e8 below the RED signals (5e-3 to 1), so it cannot be met by
a wrong placement and is not tuned to a measured value.

The tests that use this module state their Oracle line (ADR-0008): Layer 1, analytic
(the g0 momentum budget), with decomposition invariance as self-consistency on top.
"""

import os

import numpy as np

import test_suite.testutils as testutils

NAME = "user_src_exchange_test"
EPS = np.finfo(np.float64).eps
NX = 32          # mesh is NX x NX (inputs/unit_tests/user_src_exchange*_test.athinput)
BLOCKS = {1: 32, 4: 16, 16: 8}     # number of MeshBlocks -> meshblock nx1 = nx2
BUDGET = ["problem/grav=0.0", "problem/g0=0.2"]   # uniform-force momentum-budget leg
INPUTS = {
    "mhd": "user_src_exchange_test.athinput",
    "hydro": "user_src_exchange_hydro_test.athinput",
    "ionn": "user_src_exchange_ionn_test.athinput",
    "radhyd": "user_src_exchange_radhyd_test.athinput",
    "radmhd": "user_src_exchange_radmhd_test.athinput",
}


def input_path(fluid):
    return os.path.join(testutils._repo_root(), "inputs", "unit_tests", INPUTS[fluid])


def fp_path(tag, build_name=NAME):
    """Fresh fingerprint path (any stale file from an earlier run is removed)."""
    d = os.path.join(testutils.unit_build_dir(build_name), "fp")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{tag}.fp")
    if os.path.exists(p):
        os.remove(p)
    return p


def leg_args(nblocks, fpfile, extra=None):
    nb = BLOCKS[nblocks]
    return [f"meshblock/nx1={nb}", f"meshblock/nx2={nb}",
            f"problem/fp_file={fpfile}"] + (extra or [])


def read_fp(path):
    """Return (header dict, fingerprint array [nvar, 7])."""
    assert os.path.exists(path), f"no fingerprint written at {path}"
    with open(path) as f:
        tok = f.readline().split()
    hdr = {tok[i]: int(tok[i + 1]) for i in range(1, len(tok) - 1, 2)}
    return hdr, np.atleast_2d(np.loadtxt(path))


def gate(hdr):
    return NX * NX * hdr["ncycle"] * hdr["nstages"] * EPS


def assert_same(ref_path, path, label):
    """Assert the fingerprint at ``path`` equals the reference within the gate."""
    h0, f0 = read_fp(ref_path)
    h1, f1 = read_fp(path)
    assert h1["ncycle"] == h0["ncycle"], (
        f"{label}: ncycle {h1['ncycle']} != reference {h0['ncycle']}")
    assert h1["calls"] == h0["ncycle"] * h0["nstages"], (
        f"{label}: {h1['calls']} hook calls, expected once per stage")
    assert f1.shape == f0.shape, f"{label}: fingerprint shape {f1.shape} != {f0.shape}"
    tol = gate(h0)
    # scale: int |u| dV of the reference; rows that are identically zero (M3, B3 in 2-D)
    # must then match exactly
    scale = np.maximum(np.abs(f0[:, 4:5]), np.finfo(np.float64).tiny)
    worst = float((np.abs(f1 - f0) / scale).max())
    print(f"{label}: max relative fingerprint deviation {worst:.3e} (gate {tol:.3e})")
    assert worst <= tol, (
        f"{label}: multi-block result differs from the 1-block reference by {worst:.3e} "
        f"(relative to int|u|dV), above the round-off gate {tol:.3e}")
    return worst, tol
