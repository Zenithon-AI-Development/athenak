"""
resb local Ohmic heat split (issue #280).

Builds src/pgen/unit_tests/resb_ohmic_split_test.cpp: one real coupled resb super-step
(MHD::ResbSuperstep: copy-in, RKL2 step, write-back + electron heat deposit) on an
axisymmetric B_phi(r), with <mhd> resb_heat_face_split on.  The heat per cell is the
electron-energy gain.

The #193 deposit q = 1/2(b_old^2 - b_new^2) is Ohmic heating MINUS the Poynting-flux
divergence: right in total, wrong per cell, and negative where the field diffuses in.
The #280 deposit splits each face's time-integrated Ohmic loss (RKL2 stage-weighted
E_f = eta_f J_f times the mid-step J_f) half to each neighbour, with a conservative
positivity repair for super-steps much longer than the local diffusion time.

Legs:
  * bessel2 (FV constant-eta form and the variable-eta curl form): B = J1(k1 r) -
    a J1(k2 r), B(R) = 0.  Exact solution: each mode decays as exp(-eta k^2 t) and
    J_z = (1/r) d(r B)/dr = k1 J0(k1 r) e1 - a k2 J0(k2 r) e2, so the heat over the step
    is the closed-form time integral of eta J_z^2 (J0 from Bessel's integral, numpy
    only, independent of the code).  The relative L1 error of q must converge in space
    (64/128/256) and in the super-step dt (2, 0.5, 0.125); the legacy deposit has an
    O(1) error (it follows J1^2, not J0^2) and is negative where |B| grows.
  * bump inside a resistive shell (1e3 eta contrast), curl form, super-steps of 650 to
    65,000 shell cell diffusion times: q >= 0 in every cell (the repair engages) and
    sum V (dE_B + q) = 0 to round-off; the heat profile is closer to a time-resolved run
    of the same interval than a uniform-in-shell placement and the #193 deposit are.
  * legacy leg (resb_heat_face_split=false): the #193 deposit is still byte-identical
    in behaviour (negative per-cell heat where the field grows).

Oracle: Layer 1 -- analytic.  Bessel eigenmodes of the cylindrical resistive B_phi
equation dB/dt = d_r[eta (1/r) d_r(r B)] with B(R) = 0 (Jackson, Classical
Electrodynamics, 3rd ed., sec. 3.7 for the J_n / J_0 identities; zeros j_11, j_12 from
Abramowitz & Stegun Table 9.5) and the Poynting theorem: Ohmic heat = int eta J^2 dt,
sum (dE_B + Q) = 0 for a closed volume (Jackson sec. 6.7).
"""

import math
import os

import numpy as np

import test_suite.testutils as testutils

NAME = "resb_ohmic_split_test"
J11, J12 = 3.8317059702075123, 7.0155866698156188   # A&S Table 9.5
ETA, A2, R = 1.0e-2, 0.6, 1.0


def j0(x):
    """Bessel J0 from Bessel's integral J0(x) = (1/pi) int_0^pi cos(x sin t) dt
    (Abramowitz & Stegun 9.1.18; Watson 1944 sec. 2.2).  The integrand is smooth and
    periodic, so the midpoint rule converges geometrically: with 256 nodes the error is
    below 1e-15 for |x| <= 100 (the largest argument here is j_12 = 7.02)."""
    t = (np.arange(256) + 0.5) * (np.pi / 256)
    x = np.asarray(x, dtype=float)
    return np.cos(np.multiply.outer(x, np.sin(t))).mean(axis=-1)


def _rundir():
    return os.path.join(testutils.unit_build_dir(NAME), "src")


def _run(args):
    for f in os.listdir(_rundir()) if os.path.isdir(_rundir()) else []:
        if f.startswith("resb_ohmic_profile."):
            os.remove(os.path.join(_rundir(), f))
    ok = testutils.run_unit_test(NAME, args=args)
    assert ok, f"{NAME} failed its in-binary checks (see test log): {args}"
    rows = []
    for f in sorted(os.listdir(_rundir())):
        if f.startswith("resb_ohmic_profile."):
            rows.append(np.atleast_2d(np.loadtxt(os.path.join(_rundir(), f))))
    d = np.vstack(rows)
    d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 1], d[:, 2]


def _heat_exact(r, dt):
    """int_0^dt eta J_z(r,t)^2 dt for the two-mode Bessel solution (closed form)."""
    k1, k2 = J11 / R, J12 / R
    a1, a2 = k1 * j0(k1 * r), -A2 * k2 * j0(k2 * r)
    l1, l2 = ETA * k1 * k1, ETA * k2 * k2

    def integ(lam):  # int_0^dt exp(-lam t) dt
        return (1.0 - math.exp(-lam * dt)) / lam

    return ETA * (a1 * a1 * integ(2 * l1) + 2 * a1 * a2 * integ(l1 + l2)
                  + a2 * a2 * integ(2 * l2))


def _l1(r, q, qex):
    return np.sum(r * np.abs(q - qex)) / np.sum(r * np.abs(qex))


def _bessel(curl, nx, dt):
    r, q, qleg = _run([f"problem/curl={'true' if curl else 'false'}",
                       f"problem/dt_super={dt}",
                       f"mesh/nx1={nx}", f"meshblock/nx1={nx // 2}",
                       "problem/require_positive=true",
                       f"problem/check_closure={'false' if curl else 'true'}"])
    qex = _heat_exact(r, dt)
    return _l1(r, q, qex), _l1(r, qleg, qex), q.min(), qleg.min()


def _bessel_leg(curl):
    """Space (dt = 0.125: 64/128/256) and time (256 zones: dt = 2, 0.5, 0.125)
    convergence of q to the analytic heat.  Second order gives ratios of 4 (space,
    per halving) and 16 (time, per quartering); the gates ask for more than first
    order (space > 2.5 per halving, i.e. an observed order > 1.3; time > 4 per
    quartering) because each refinement also carries the other error's floor."""
    tag = "curl" if curl else "FV"
    es = [_bessel(curl, nx, 0.125) for nx in (64, 128, 256)]
    et = [_bessel(curl, 256, dt)[0] for dt in (2.0, 0.5)] + [es[2][0]]
    print(f"{tag}: space L1 " + " ".join(f"{e[0]:.3e}" for e in es)
          + "; time L1 " + " ".join(f"{e:.3e}" for e in et)
          + f"; legacy L1 {es[0][1]:.3f}")
    for a, b in zip(es, es[1:]):
        assert a[0] / b[0] > 2.5, f"{tag}: space ratio {a[0] / b[0]:.2f}"
    for a, b in zip(et, et[1:]):
        assert a / b > 4.0, f"{tag}: time ratio {a / b:.2f}"
    assert all(e[2] >= 0.0 for e in es), f"{tag}: negative heat"
    # RED evidence: the legacy deposit follows J1^2 instead of J0^2 (O(1) error) and
    # cools the cells where |B| grows
    assert es[0][1] > 0.3 and es[0][3] < 0.0, f"{tag}: legacy deposit not O(1) wrong"


def test_bessel_fv_form():
    """Constant-eta FV form (the default resb operator)."""
    _bessel_leg(False)


def test_bessel_curl_form():
    """Variable-eta curl form (the resb_eta_local operator)."""
    _bessel_leg(True)


# Stiff legs: a resistive shell (eta0 * 1e3 on 0.45 <= r < 0.7, eta0 = 2e-5 elsewhere)
# around a B_phi bump, curl form.  In the shell the cell diffusion time dx^2/eta is
# 7.6e-4 at 256 zones, so super-steps of 0.5, 5 and 50 are about 650 to 65,000 cell
# diffusion times.  The low-eta region outside the shell keeps the field off the wall,
# so the volume is closed (no Poynting flux through r = R) and the closure is exact.
SHELL = ["problem/profile=bump", "problem/curl=true", "problem/eta_contrast=1000",
         "problem/eta0=2e-5", "problem/r_eta2=0.7"]


def test_contrast_positive_and_closed():
    """Stiff super-steps: q >= 0 and exact energy closure, checked in the binary."""
    for nx, dt in ((64, 0.5), (256, 0.5), (256, 5.0), (256, 50.0)):
        r, q, qleg = _run(SHELL + [f"problem/dt_super={dt}", f"mesh/nx1={nx}",
                                   f"meshblock/nx1={nx // 4}",
                                   "problem/check_closure=true",
                                   "problem/require_positive=true"])
        # q >= 0 holds by construction of the repair (a sanity check); the legacy
        # deposit is negative
        assert q.min() >= -1e-12 * q.max() and qleg.min() < 0.0


def test_stiff_accuracy_vs_resolved():
    """Stiff super-step vs the same time covered by resolved steps (dt/n = 1e-3, about
    a third of the shell's cell diffusion time at 128 zones; n = 500 and 2000 agree to
    L1 2e-5).  In this regime RKL2 is not L-stable, its stiff modes make the local split
    inexact and its field misses part of the total heat, so no small absolute bound
    holds.  The gate is a locality test: the #280 profile (relative L1, r-weighted) must
    be closer to the resolved profile than the same total heat spread uniformly over the
    resistive shell (a placement that knows only where eta is large) and than the #193
    deposit."""
    for dt in (0.5, 5.0):
        base = SHELL + [f"problem/dt_super={dt}", "mesh/nx1=128", "meshblock/nx1=32"]
        r, q, qleg = _run(base)
        _, qref, _ = _run(base + [f"problem/n_steps={int(round(dt / 1e-3))}"])
        shell = (r >= 0.45) & (r < 0.7)
        qshell = np.where(shell, np.sum(r * q) / np.sum(r * shell), 0.0)
        e_new, e_leg, e_sh = _l1(r, q, qref), _l1(r, qleg, qref), _l1(r, qshell, qref)
        print(f"stiff dt={dt}: L1 vs resolved: #280 {e_new:.3f}, uniform-in-shell "
              f"{e_sh:.3f}, #193 {e_leg:.3f}")
        assert e_new < e_sh and e_new < e_leg, (
            f"dt={dt}: #280 {e_new:.3f} not below uniform-in-shell {e_sh:.3f} / "
            f"#193 {e_leg:.3f}")


def test_flag_off_deposits_field_energy_drop():
    """resb_heat_face_split=false: the deposit is the #193 per-cell field-energy drop
    (byte-identity of the default path against main is covered by the existing resb
    tests in the fast tier)."""
    r, q, qleg = _run(["mhd/resb_heat_face_split=false"])
    assert np.max(np.abs(q - qleg)) <= 1e-14 * np.max(np.abs(qleg))
