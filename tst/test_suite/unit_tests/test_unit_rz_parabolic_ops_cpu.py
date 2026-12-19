"""
(r,z) check of the grey FLD, anisotropic conduction and alpha-diffusion operators
(#309 item 10, #346, #427).

Builds src/pgen/unit_tests/rz_parabolic_ops_test.cpp
(-D PROBLEM=unit_tests/rz_parabolic_ops_test) into tst/build_unit, runs it on the 2-D
axisymmetric (r,z) mesh of ADR-0016 (cylindrical, nx2 = 1, nx3 > 1, one MeshBlock,
r in [0, 1] with the axis at r = 0, z in [-0.75, 0.75]) at nx1 = nx3 = 32, 64 and 128,
and gates the convergence of the operator action against a closed form.

Each run evaluates the operator action (ApplyBoundary, then OperatorAction) on
u0 + eps phi, phi = J0(k r) cos(kz (z - z0)), k = j11/R, kz = pi/L, and compares the odd
part in eps, [M(u0 + eps phi) - M(u0 - eps phi)]/2, with the closed form
-Lambda eps phi. Batteries: grey FLD in the optically thick limit, Lambda = D (k^2 +
kz^2), D = c/(3 chi); anisotropic conduction with b = z-hat, Lambda = kappa_perp k^2 +
kappa_par kz^2 (kappa_par/kappa_perp ~ 34); with b = phi-hat, Lambda = kappa_perp (k^2 +
kz^2); and the alpha-particle energy diffusion operator with a constant D and no flux
limiter (linear), Lambda = D (k^2 + kz^2). Inside each run (binding in C++): the pure
axial mode cos(kz (z - z0)) must equal D, and kappa_par (b = z-hat), times the exact
DCT-II eigenvalue of the copy-ghost three-point Laplacian, to a stated round-off +
linearisation bound; every other conserved component of the conduction action is 0.

#427 (memory safety in the (r,z) mode).  The alpha operator's ghost fill used to run its
x2 pass whenever the mesh was not 1D, so in (r,z) (nx2 = 1, no x2 ghosts) it wrote
j = js-1, js-2, je+1, je+2: with LayoutRight these are other k rows of the field, and
at k = 0 / n3-1 the neighbouring components of the array.  The C++ puts E in component 1
of a 3-component array with sentinels in components 0 and 2 and requires them unchanged
bit for bit, and the pure axial alpha mode equal to D times the DCT-II eigenvalue (both
fail before the fix).  It also requires axisymmetric = true and false to give
bit-identical actions (x2 is inactive).  A second leg builds the same test with Kokkos
bounds checking on (Kokkos_ENABLE_DEBUG_BOUNDS_CHECK, which aborts on any View index
outside its extent) and runs it at 32^2: the ghost fill, flux and divergence kernels of
every operator in this file are then checked index by index in the (r,z) mode (one
MeshBlock with physical walls, so no neighbour buffers or flux correction are involved).

Oracle: Layer 1 -- analytic.  J0'' + J0'/r = -J0 (Abramowitz & Stegun 1964, 9.1.1;
j11 from Table 9.5) gives lap phi = -(k^2 + kz^2) phi with zero flux on every face
(J1(j11) = 0, sin(0) = sin(pi) = 0); the DCT-II eigenvalue -(4/dz^2) sin^2(kz dz/2)
(Strang 1999, SIAM Rev. 41, 135) for the pure axial mode.  Binding here: for each
battery and each of three norms of |M - exact|/max|exact| (max over all cells except
the outer radial ring, axis and z-end cells included; max over the outer ring; volume-
weighted L1), the observed order p = log2(e_h/e_{h/2}) of both resolution pairs must
satisfy |p - 2| <= log2(4/3) (error ratio between 3 and 16/3).

Tolerance derivation.  The test samples the exact field at cell centres, so its error
is the local truncation error of the centred finite-volume stencil, e = C h^2 + O(h^4)
(the stencil is symmetric, so the odd powers cancel), and the ratio e_h/e_{h/2} tends
to 4.  The band 3..16/3 (one third of an order either side of p = 2) is wide enough for
the O(h^2) relative correction to the ratio at 32 cells (measured ratios 3.99-4.00) and
narrow enough to reject a first-order error (ratio 2) or a resolution-independent one
(ratio 1).  The outer radial ring needs one derived correction: its copy ghost sets the
r = R face flux to zero, while the centred difference of the exact field across r = R is
(h^2/24) phi'''(R) != 0, a first-order closure error.  The C++ adds that exact term,
-(R/(r_ie h)) d_r eps (phi(R + h/2) - phi(R - h/2))/h, to the ring's closed form (it is
an identity of the scheme, not a fitted value); without it the ring error is
non-monotone (7.0e-6, 9.9e-5, 7.5e-5 for FLD), which is reported as `ringraw` only.  The
z ends need no correction: the cosine is even about z0 and z0 + L, so the copy ghost is
the exact ghost.  Non-vacuity: at every resolution each gated error must exceed 100x
the error of the pure axial exact check of the same run (its round-off +
linearisation floor), so the ratios measure truncation, not noise.  The limiters do not
act: the Larsen R <= 6e-6 (FLD) and 3.4e-4 (conduction cap), so their cubic terms are
<= 7e-9 relative (asserted in C++ to be < 1e-3 of the truncation error); the
Sharma-Hammett slope is multiplied by b_r = 0 (b = z-hat) or b.grad T = 0 (b = phi-hat).
"""

# Modules
import math
import os
import re
import subprocess

import test_suite.testutils as testutils

_NAME = "rz_parabolic_ops_test"
_RES = (32, 64, 128)
_CASES = {  # gated battery -> its same-run exact check (round-off/linearisation floor)
    "fld": "fld_axial_exact",
    "acond_bz": "acond_bz_axial_exact",
    "acond_bphi": "acond_bz_axial_exact",
    "alpha": "alpha_axial_exact",
}
_NORMS = ("maxint", "ring", "l1")
_P_BAND = math.log2(4.0 / 3.0)  # |p - 2| <= log2(4/3): ratio in [3, 16/3]
_FLOOR = 100.0  # gated error must exceed 100x the same-run exact-check error


def _deck():
    root = testutils._repo_root()
    return os.path.join(root, "inputs", "unit_tests", _NAME + ".athinput")


def _errors(n, exe=None):
    """Rerun the built binary at nx1 = nx3 = n; return {case: {norm: value}}."""
    if exe is None:
        exe = os.path.join(testutils.unit_build_dir(_NAME), "src", "athena")
    args = [f"{b}/{x}={n}" for b in ("mesh", "meshblock") for x in ("nx1", "nx3")]
    out = subprocess.run(
        [exe, "-i", _deck()] + args,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    assert out.returncode == 0, f"{_NAME} at n={n} failed:\n{out.stdout[-3000:]}"
    res = {}
    for line in out.stdout.splitlines():
        m = re.search(r"RESULT case=(\S+) (.*)", line)
        if m:
            res[m.group(1)] = {
                k: float(v) for k, v in re.findall(r"(\w+)=([-+0-9.eE]+)", m.group(2))
            }
    return res


def check_convergence(exe=None):
    """Gate the order of every battery over _RES; return the list of failures."""
    errs = {n: _errors(n, exe) for n in _RES}
    failures = []
    for case, exact in _CASES.items():
        for norm in _NORMS:
            e = [errs[n][case][norm] for n in _RES]
            for n, en in zip(_RES, e):
                floor = max(errs[n][exact]["maxint"], errs[n][exact]["ring"])
                if not en > _FLOOR * floor:
                    failures.append(f"{case}/{norm} n={n}: {en:.3e} <= 100x {floor:.3e}")
            for (n0, e0), (n1, e1) in zip(zip(_RES, e), zip(_RES[1:], e[1:])):
                p = math.log2(e0 / e1)
                print(f"{case:10s} {norm:6s} {n0:4d}->{n1:4d}: "
                      f"{e0:.4e} -> {e1:.4e}  p = {p:.3f}")
                if abs(p - 2.0) > _P_BAND:
                    failures.append(f"{case}/{norm} {n0}->{n1}: order p = {p:.3f}")
    return failures


def test_rz_parabolic_ops():
    """Single-run checks at 32^2, then second-order convergence over 32, 64, 128."""
    assert testutils.run_unit_test(_NAME), f"{_NAME} reported a failing check"
    failures = check_convergence()
    assert not failures, "; ".join(failures)


def test_rz_parabolic_ops_bounds_check():
    """#427: the same single-run checks in a Kokkos bounds-checked build (32^2)."""
    name = _NAME + "_bounds"
    build_dir = testutils.unit_build_dir(name)
    repo_root = testutils._repo_root()
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Kokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON",
             "-D", f"PROBLEM=unit_tests/{_NAME}", "-B", build_dir]
        ), "CMake configuration (bounds check)"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "build"
    finally:
        os.chdir(original_dir)
    exe = os.path.join(build_dir, "src", "athena")
    out = subprocess.run(
        [exe, "-i", _deck()], capture_output=True, text=True, errors="replace",
        check=False,
    )
    assert out.returncode == 0, (
        f"bounds-checked {_NAME} failed (an index out of range aborts):\n"
        f"{out.stdout[-3000:]}\n{out.stderr[-3000:]}"
    )
