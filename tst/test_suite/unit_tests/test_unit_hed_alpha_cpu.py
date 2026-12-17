"""
Alpha-particle energy transport (issue #240; Ellison et al. 2025 sec. 2.1.1, 3.6).

Builds src/pgen/unit_tests/hed_alpha_test.cpp: an alpha energy density E_a (passive
scalar) with a manufactured profile in a static heavy gas, transported by <alpha>
(RKL2 diffusion dE/dt = div(D grad E) + exact exponential deposition E/tau).  The pgen
checks the closed-box identity sum(IEN + E_a)dV = const (+ burn tally), the deposited
tally and positivity, and dumps the final profile; this wrapper compares it with the
analytic solution of dE/dt = D lap E - E/tau, computed here independently:

  * cos_cartesian : E = A + B cos(kx), periodic.  Mean A e^{-t/tau} (exact);
                    mode B e^{-(D k_h^2 + 1/tau) t} with the discrete-Laplacian
                    eigenvalue k_h^2 = (2 - 2 cos k dx)/dx^2 (RKL2 error only), and
                    within 0.1% of the continuum k^2; plasma gain = the deposited
                    integral of the same modes.  Repeated on 4 MeshBlocks
                    (block-boundary exchange): identical to round-off.
  * j0_cylinder   : E = A + B J0(j11 r/R) in r (axis + insulated wall): volume mean
                    decays as A e^{-t/tau} exactly; the J0 amplitude approaches the
                    continuum decay at second order (32 -> 64 zones).
  * partition_3t  : ideal 3T track, f_ele = 0.3: e_ele gains 0.3 of the deposit.
  * spitzer_tau   : hot D plasma (5 keV, 1 g/cc, no burn): E decays at 2/tau_s with
                    tau_s from Stix's numeric fast-ion law (independent of the code's
                    cgs formula);
  * slowing_diff  : the default model (spitzer + D = v_a^2 tau_s/3 + limiter) on a cos
                    mode at 100 g/cc: decay rate D k_h^2 + 2/tau_s;
  * stiff         : uniform E_a with a very stiff D leaves the gas bit-for-bit unchanged;
  * cos_x2_2d     : 2-D Cartesian mode along x2 (x2 flux, 2 MeshBlocks);
  * dt_burn_alpha : DT burn feeding E_a with tau -> 0 and no transport reproduces the
                    burn-only 0-D ODE (test_unit_hed_burn_cpu oracle).
  * step_limiter  : step profile: with the limiter the front stays behind x0 + v_a t,
                    without it the same D spreads far.

Oracle: Layer 1 -- analytic.  Manufactured eigenmode solutions of the diffusion +
deposition equation, the cgs Spitzer drag formula and the independent burn ODE.
"""

import math
import os

import sys

import numpy as np

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_hed_burn_cpu as burn

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import athena_read  # noqa: E402

NAME = "hed_alpha_test"
A, B, D, TAU = 1.0, 0.5, 0.05, 0.4
J11 = 3.8317059702075123


def _rundir():
    return os.path.join(testutils.unit_build_dir(NAME), "src")


def _run(args):
    for f in ("hed_alpha_profile.txt", "hed_alpha_modes.txt", f"{NAME}.user.hst"):
        path = os.path.join(_rundir(), f)
        if os.path.exists(path):
            os.remove(path)
    assert testutils.run_unit_test(NAME, args=args), f"{NAME} failed (see test log)"
    d = np.loadtxt(os.path.join(_rundir(), "hed_alpha_profile.txt"))
    return d[:, 0], d[:, 1], d[:, 2], d[:, 3]


def _cos_leg(extra=None, nx=64, t=0.5, dt=0.01):
    x, e_a, eint, _ = _run([f"mesh/nx1={nx}", f"time/tlim={t}"] + (extra or []))
    dx = 1.0 / nx
    k = 2.0 * math.pi
    c = np.cos(k * x)
    am, bm = e_a.mean(), 2.0 * np.mean((e_a - e_a.mean()) * c)
    lam_h = D * (2.0 - 2.0 * math.cos(k * dx)) / dx**2
    lam = D * k * k
    assert abs(am / (A * math.exp(-t / TAU)) - 1.0) < 1e-12, "mean E_a decay"
    assert abs(bm / (B * math.exp(-(lam_h + 1 / TAU) * t)) - 1.0) < 1e-4, (
        "cos mode vs the discrete-Laplacian solution"
    )
    assert abs(bm / (B * math.exp(-(lam + 1 / TAU) * t)) - 1.0) < 2e-3, (
        "cos mode vs the continuum solution"
    )
    assert np.max(np.abs(e_a - am - bm * c)) < 1e-6 * A, "E_a is not a pure mode"
    # plasma: gain = deposited integral of the modes (Lie step: diffuse, then deposit)
    n = round(t / dt)
    g, q = math.exp(-lam_h * dt), -math.expm1(-dt / TAU)
    disc = sum(B * (g * math.exp(-dt / TAU)) ** j * g * q for j in range(n))
    eint0 = 1.0 / (2.0 / 3.0)
    gm = eint.mean() - eint0
    gb = 2.0 * np.mean((eint - eint.mean()) * c)
    assert abs(gm / (A * -math.expm1(-t / TAU)) - 1.0) < 1e-6, "plasma mean gain"
    assert abs(gb / disc - 1.0) < 1e-4, "plasma cos-mode gain"
    return e_a


def test_cos_cartesian():
    """Periodic cosine mode: exact mean decay, discrete-eigenvalue mode decay."""
    one = _cos_leg()
    # the same run on 4 MeshBlocks (internal block-face exchange each RKL2 stage)
    four = _cos_leg(["meshblock/nx1=16"])
    assert np.max(np.abs(four - one)) < 1e-13, "4-block run differs from 1 block"


def test_j0_cylinder():
    """Cylindrical J0 mode: exact volume-mean decay, 2nd-order convergence of the mode."""
    t = 0.5
    errs = []
    for nx in (32, 64):
        x, e_a, _, _ = _run([
            "coord/system=cylindrical", "mesh/ix1_bc=axis", "mesh/ox1_bc=reflect",
            "problem/profile=j0", f"mesh/nx1={nx}", f"meshblock/nx1={nx}",
            f"time/tlim={t}"])
        dx = 1.0 / nx
        w = (x + 0.5 * dx) ** 2 - (x - 0.5 * dx) ** 2      # cell volume ~ r dr
        j0 = np.array([sum((-0.25 * (J11 * r) ** 2) ** m / math.factorial(m) ** 2
                           for m in range(40)) for r in x])
        # project on {1, J0} with the volume weight (J0 has zero volume mean at kR=j11)
        mean = np.sum(w * e_a) / np.sum(w)
        # diffusion conserves sum(E dV) in the insulated cylinder, so the volume mean
        # decays only by deposition: mean(t) = mean(0) e^{-t/tau}, mean(0) from the seed
        mean0 = A + B * np.sum(w * j0) / np.sum(w)
        assert abs(mean / (mean0 * math.exp(-t / TAU)) - 1.0) < 1e-12, "volume-mean decay"
        bm = np.sum(w * (e_a - mean) * j0) / np.sum(w * j0 * j0)
        errs.append(abs(bm / (B * math.exp(-(D * J11**2 + 1 / TAU) * t)) - 1.0))
    assert errs[1] < 5e-3, f"J0 mode off the continuum by {errs[1]:.2e}"
    assert errs[0] / errs[1] > 3.0, f"J0 mode not 2nd order: {errs}"


def test_partition_3t():
    """Ideal 3T track: the electrons get f_ele of the deposited alpha energy."""
    t, fe = 0.5, 0.3
    x, e_a, eint, eele = _run([
        "mhd/nscalars=2", "mhd/ele_pdv=true", "alpha/alpha_scalar=1",
        f"alpha/f_ele={fe}", "problem/profile=uniform", "problem/fele0=0.5",
        f"time/tlim={t}"])
    eint0 = 1.5
    dep = A * -math.expm1(-t / TAU)
    assert np.max(np.abs(e_a / (A * math.exp(-t / TAU)) - 1.0)) < 1e-12
    assert np.max(np.abs((eint - eint0) / dep - 1.0)) < 1e-10, "plasma gain"
    assert np.max(np.abs((eele - 0.5 * eint0) / (fe * dep) - 1.0)) < 1e-10, "e_ele share"


# Stix (1972) / NRL formulary numeric fast-ion slowing-down time on electrons:
# tau_s = 6.27e8 A T_e^1.5 / (Z^2 n_e lnL) [s], T_e in eV, n_e in cm^-3 (alpha: A=4, Z=2).
# The ENERGY loss rate of a fast ion on electrons is 2/tau_s (dE/dt = -2E/tau_s).
def stix_tau_s(t_ev, ne, lnl=7.0):
    return 6.27e8 * 4.0 * t_ev**1.5 / (4.0 * ne * lnl)


V_ALPHA = math.sqrt(2.0 * 3.52 * 1.602176634e-6 / 6.6446573e-24)   # cm/s, 3.52 MeV
HOT = ["units/length_cgs=0.01", "units/density_cgs=1.0", "units/velocity_cgs=1.0e7",
       "burn/fuel=dd", "burn/d_fraction=1.0", "burn/t_min_kev=1000.0",
       "alpha/tau_model=spitzer"]


def _hot_args(t_kev, rho):
    m_i = burn.ion_mass(1.0)
    kfac = burn.P_U * m_i / (burn.RHO_U * burn.KEV)
    p0 = rho * t_kev / kfac
    return m_i, p0, HOT + [f"burn/ideal_t_kev={kfac!r}", f"problem/rho0={rho!r}",
                           f"problem/p0={p0!r}"]


def test_spitzer_tau():
    """5 keV, 1 g/cc D (no burn): E_a decays at 2/tau_s, tau_s from Stix's numeric law."""
    t_kev, t = 5.0, 0.2
    m_i, p0, args = _hot_args(t_kev, 1.0)
    ea0 = 1.0e-5 * p0 / (2.0 / 3.0)
    x, e_a, _, _ = _run(args + [
        "alpha/diff_model=none", "problem/profile=uniform", f"problem/a_mean={ea0!r}",
        f"time/tlim={t}", "time/dt_max=0.0"])
    tau_s = stix_tau_s(t_kev * 1e3, 1.0 / m_i) / burn.T_U
    assert 0.05 < tau_s < 0.2, f"unexpected tau_s {tau_s}"
    rate = -math.log(np.mean(e_a) / ea0) / t
    # the numeric 6.27e8 carries 3 figures; deposit heating (1e-5) is negligible
    assert abs(rate * tau_s / 2.0 - 1.0) < 3e-3, (
        f"alpha energy loss rate {rate:.4e} != 2/tau_s = {2 / tau_s:.4e}"
    )


def test_slowing_diffusion():
    """Default tau and D models (spitzer + slowing D) on a cos mode in a 5 keV, 100 g/cc
    D plasma: decay rate D k_h^2 + 2/tau_s with D = v_a^2 tau_s / 3.  The limiter is off
    here: with mfp k ~ 0.9 it would (correctly) slow the mode by ~10%."""
    t_kev, rho, t = 5.0, 100.0, 1.0e-3
    m_i, p0, args = _hot_args(t_kev, rho)
    ea0 = 1.0e-6 * p0 / (2.0 / 3.0)
    nx = 64
    _run(args + ["alpha/diff_model=slowing", "alpha/flux_limit=false",
                 "problem/profile=cos",
                 f"problem/a_mean={ea0!r}", f"problem/a_amp={0.5 * ea0!r}",
                 f"time/tlim={t}", "time/dt_max=1.0e-4", f"mesh/nx1={nx}"])
    mean, amp = np.loadtxt(os.path.join(_rundir(), "hed_alpha_modes.txt"))
    tau_s = stix_tau_s(t_kev * 1e3, rho / m_i) / burn.T_U
    d = (V_ALPHA * burn.T_U / burn.LEN) ** 2 * tau_s / 3.0
    assert V_ALPHA * burn.T_U / burn.LEN * tau_s < 1.0, "mfp cap would be active"
    k, dx = 2.0 * math.pi, 1.0 / nx
    lam_h = d * (2.0 - 2.0 * math.cos(k * dx)) / dx**2
    assert abs(mean / (ea0 * math.exp(-2.0 * t / tau_s)) - 1.0) < 1e-2, "mean decay"
    expect = 0.5 * ea0 * math.exp(-(lam_h + 2.0 / tau_s) * t)
    assert abs(amp / expect - 1.0) < 1e-2, f"mode {amp:.4e} vs {expect:.4e}"
    assert lam_h * t > 0.1, "diffusion must matter in this leg"


def test_stiff_frozen_background():
    """Uniform E_a, very stiff D, no deposition: the gas state is bit-for-bit the same
    as with no alpha diffusion at all (the RKL2 step runs on a one-variable E_a copy)."""
    common = ["problem/profile=uniform", "alpha/tau=1.0e30", "time/nlim=5"]
    _, e_s, eint_s, _ = _run(common + ["alpha/diff_coef=1.0e5"])
    _, e_n, eint_n, _ = _run(common + ["alpha/diff_model=none"])
    assert np.array_equal(eint_s, eint_n), "gas state changed by a no-op alpha diffusion"
    assert np.max(np.abs(e_s / e_n - 1.0)) < 1e-8, "uniform E_a drifted"


def test_cos_x2_2d():
    """2-D Cartesian, cos mode along x2: the x2 flux and the 2-D stable dt."""
    t, n2 = 0.5, 64
    _run(["problem/profile=cos2", "mesh/nx1=4", "meshblock/nx1=4", f"mesh/nx2={n2}",
          f"meshblock/nx2={n2 // 2}", "mesh/x2max=1.0", f"time/tlim={t}"])
    mean, amp = np.loadtxt(os.path.join(_rundir(), "hed_alpha_modes.txt"))
    k, dx = 2.0 * math.pi, 1.0 / n2
    lam_h = D * (2.0 - 2.0 * math.cos(k * dx)) / dx**2
    assert abs(mean / (A * math.exp(-t / TAU)) - 1.0) < 1e-12
    assert abs(amp / (B * math.exp(-(lam_h + 1 / TAU) * t)) - 1.0) < 1e-4


def test_dt_burn_alpha():
    """DT burn -> E_a, deposited at once: reproduces the burn-only 0-D ODE."""
    xd, p0, tlim = 0.5, 30.0, 0.05
    kfac = burn.P_U * burn.ion_mass(xd) / (burn.RHO_U * burn.KEV)
    hst = os.path.join(_rundir(), f"{NAME}.user.hst")
    _run(["units/length_cgs=0.01", "units/density_cgs=1.0", "units/velocity_cgs=1.0e7",
          "coord/system=cylindrical", "mesh/ix1_bc=axis", "mesh/ox1_bc=reflect",
          "mesh/nx1=16", "meshblock/nx1=16",
          f"burn/ideal_t_kev={kfac!r}", "alpha/tau=1.0e-7", "alpha/diff_model=none",
          "problem/rho0=1.0", f"problem/p0={p0}", "problem/profile=uniform",
          "problem/a_mean=0.0", f"time/tlim={tlim}", "time/dt_max=0.0",
          "time/cfl_number=0.05", f"output1/dt={tlim / 10}"])
    with open(hst) as fh:
        lines = fh.readlines()
    names = [c.split("=")[1] for c in
             [ln for ln in lines if ln.startswith("#")][-1].strip("# \n").split()]
    data = np.loadtxt([ln for ln in lines if not ln.startswith("#")], ndmin=2)
    h = {nm: data[:, k] for k, nm in enumerate(names)}
    ref, _ = burn.oracle(xd, 1.0, p0, 0.0, 0.0, 1.0, tlim, h["time"])
    for c, k in (("yield_n", 0), ("edep_tn", 2), ("bw_Ti", 3)):
        rel = np.max(np.abs(h[c][1:] / ref[1:, k] - 1.0))
        assert rel < 2e-3, f"{c} off the burn ODE by {rel:.2e}"
    # all alpha energy deposited: E_alpha ~ 0, edep_a ~ alpha share of edep_tn
    assert np.max(np.abs(h["E_alpha"])) < 1e-6 * h["edep_tn"][-1]
    assert h["edep_a"][-1] > 0.9 * h["edep_tn"][-1]


def test_step_limiter():
    """Step profile, limiter on: the flux is capped at free streaming v_a E, so the
    front cannot run ahead of x0 + v_a t; without the limiter the same D spreads far."""
    v = V_ALPHA / 1.0e9                       # code velocity with velocity_cgs = 1e9
    t = 0.05
    common = ["units/velocity_cgs=1.0e9", "problem/profile=step", "alpha/diff_coef=5.0",
              "mesh/ix1_bc=reflect", "mesh/ox1_bc=reflect", "meshblock/nx1=16",
              f"time/tlim={t}", "time/dt_max=0.005"]
    x, lim, _, _ = _run(common + ["alpha/flux_limit=true"])
    _, free, _, _ = _run(common + ["alpha/flux_limit=false"])
    ahead = x > 0.5 + v * t + 3.0 / 64
    total = np.sum(lim)
    assert np.sum(lim[ahead]) < 1e-3 * total, "limited front ran ahead of v_a t"
    assert np.sum(free[ahead]) > 0.05 * np.sum(free), "unlimited D should spread far"


# ---- #293: mesh refinement and outflow walls ------------------------------------------
# #349: the outflow legs also read the user history: eout_a closes E_alpha + edep_a +
# eout_a = E_alpha(0) and follows the Robin wall loss at every output time (also on 4
# ranks in test_unit_hed_alpha_mpicpu.py).
SMR_BLOCKS = """
<mesh_refinement>
refinement = static

<refined_region1>
level = 1
x1min = 0.375
x1max = 0.625
x2min = 0.0
x2max = 0.5
x3min = 0.0
x3max = 1.0
"""

AMR_BLOCKS = """
<mesh_refinement>
refinement          = adaptive
num_levels          = 2
refinement_interval = 2
ncycle_check        = 1
max_nmb_per_rank    = 256

<amr_criterion1>
method = user
"""


def refined_deck(tmp_path, blocks, name):
    """The default deck with refinement blocks appended (the command line cannot add
    blocks)."""
    deck = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        NAME + ".athinput")
    with open(deck) as f:
        text = f.read()
    path = tmp_path / name
    path.write_text(text + blocks)
    return str(path)


def _run_deck(deck, args):
    for f in ("hed_alpha_profile.txt", "hed_alpha_modes.txt", f"{NAME}.user.hst"):
        path = os.path.join(_rundir(), f)
        if os.path.exists(path):
            os.remove(path)
    assert testutils.run_unit_test(NAME, input_file=deck, args=args), (
        f"{NAME} failed (see test log)"
    )
    return np.loadtxt(os.path.join(_rundir(), "hed_alpha_modes.txt"))


def _sampled_mean(cells):
    """Volume mean of the t=0 profile A + B cos(2 pi x) sampled at the cell centres of
    a 1-D mesh given as (x_lo, x_hi, n) pieces.  On a mixed coarse/fine mesh the cos
    part does not sum to zero (+4.8e-5 for the SMR mesh)."""
    tot = 0.0
    for lo, hi, n in cells:
        dx = (hi - lo) / n
        tot += sum(dx * (A + B * math.cos(2.0 * math.pi * (lo + (i + 0.5) * dx)))
                   for i in range(n))
    return tot


def _check_refined_cos(mean, amp, t, label, mean0=A):
    # diffusion conserves sum(E dV) only if the fine->coarse flux correction works, and
    # the deposition is pointwise exact: the volume mean decays exactly as
    # mean0 e^{-t/tau}, mean0 the volume mean of the sampled initial profile
    assert abs(mean / (mean0 * math.exp(-t / TAU)) - 1.0) < 1e-12, f"{label}: mean decay"
    # the mode follows the continuum decay (coarse cells dx = 1/64 set the error)
    lam = D * (2.0 * math.pi) ** 2
    rel = abs(amp / (B * math.exp(-(lam + 1 / TAU) * t)) - 1.0)
    print(f"### #293 {label}: cos mode vs continuum rel err {rel:.2e}")
    assert rel < 3e-3, f"{label}: cos mode off the continuum by {rel:.2e}"


def test_cos_smr(tmp_path):
    """#293 SMR: the cosine leg with a refined patch x1 in (0.375, 0.625) (4 root
    MeshBlocks, the two central ones refined): exact mean decay and closed-box identity
    through the coarse/fine faces, mode decay vs the continuum."""
    deck = refined_deck(tmp_path, SMR_BLOCKS, "alpha_smr.athinput")
    mean, amp = _run_deck(deck, ["meshblock/nx1=16", "time/tlim=0.5"])
    # the root mesh is 64 cells; the two central root blocks are refined at t = 0
    mean0 = _sampled_mean([(0.0, 0.25, 16), (0.25, 0.75, 64), (0.75, 1.0, 16)])
    _check_refined_cos(mean, amp, 0.5, "SMR", mean0)


def test_cos_amr(tmp_path):
    """#293 AMR: the cosine leg on a dynamic mesh: a user criterion refines the blocks
    in x1 in (0.25, 0.75) for the first 20 cycles and de-refines them after, so E_a goes
    through prolongation and restriction; the pgen checks the mesh refined and the
    closed-box identity."""
    deck = refined_deck(tmp_path, AMR_BLOCKS, "alpha_amr.athinput")
    mean, amp = _run_deck(deck, ["meshblock/nx1=16", "time/tlim=0.5",
                                 "problem/amr_until=20"])
    _check_refined_cos(mean, amp, 0.5, "AMR")


def robin_mean(v, d, t, nterms=200):
    """Mean over x in (-1/2, 1/2) of E(x, t) for dE/dt = d E'' with E(x, 0) = 1 and the
    Marshak vacuum walls -d E'(+-1/2) = +-(v/2) E(+-1/2): the series over the symmetric
    eigenmodes cos(k x), d k tan(k/2) = v/2 (roots by bisection)."""
    g = v / (2.0 * d)
    total = 0.0
    for n in range(nterms):
        lo, hi = 2.0 * n * math.pi + 1e-12, (2.0 * n + 1.0) * math.pi - 1e-12
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid * math.tan(0.5 * mid) < g:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        s = math.sin(0.5 * k)
        norm = 0.5 + math.sin(k) / (2.0 * k)
        c = (2.0 * s / k) / norm
        total += c * (2.0 * s / k) * math.exp(-d * k * k * t)
    return total


def _alpha_hist():
    """The pgen's user history (AppendBurnHistory columns) as a dict of arrays (_run
    removes the previous run's file first)."""
    return athena_read.hst(os.path.join(_rundir(), f"{NAME}.user.hst"))


def check_eout_history(h, v, d, gate):
    """#349: the outflow run's history carries eout_a, and it accounts for the energy
    that left.

    Closure (no burn, tau -> inf): E_alpha + edep_a + eout_a = E_alpha(0) at every row
    to round-off.  eout_a is the tallied drop of the same E_a integral, so this checks
    the column wiring, scaling and rank reduction, not the physics.  The physics check:
    eout_a(t) = (box volume 0.5) x (1 - mean_Robin(t)), the energy the continuum solution
    has lost through the Marshak walls, at every output time (not only the end), within
    the final-mean gate of the same leg, here relative to E_alpha(0).  By the closure
    this is the volume-mean check of #293 applied at each output time; an independent
    per-face wall-flux tally is a follow-up."""
    assert "eout_a" in h, f"outflow history lacks eout_a (columns {list(h.keys())})"
    e0 = h["E_alpha"][0]
    assert abs(e0 - 0.5) < 1e-12 and h["eout_a"][0] == 0.0
    total = h["E_alpha"] + h["edep_a"] + h["eout_a"]
    assert np.max(np.abs(total / e0 - 1.0)) < 1e-12, "E_alpha+edep_a+eout_a != E_alpha(0)"
    worst = 0.0
    for tk, ek in zip(h["time"][1:], h["eout_a"][1:]):
        lost = 0.5 * (1.0 - robin_mean(v, d, tk))
        worst = max(worst, abs(ek - lost) / 0.5)
    print(f"### #349 eout_a vs Robin D={d}: worst |eout_a - lost|/E0 = {worst:.3e}")
    assert worst < gate, f"eout_a off the Robin wall loss by {worst:.2e} of E0"


def _outflow_errs(d, t, nxs, gate=None):
    """Run the uniform slab with outflow walls at each nx; check the eout tally (and,
    with gate, the #349 history columns on the finest run)."""
    v = V_ALPHA / 1.0e9
    common = ["units/velocity_cgs=1.0e9", "problem/profile=uniform",
              f"alpha/diff_coef={d}", "alpha/tau=1.0e30", "alpha/flux_limit=false",
              "mesh/ix1_bc=outflow", "mesh/ox1_bc=outflow", "meshblock/nx1=16",
              f"time/tlim={t}", "time/dt_max=0.002"]
    exact = robin_mean(v, d, t)
    errs = []
    for nx in nxs:
        _run(common + [f"mesh/nx1={nx}", "alpha/boundary=outflow"])
        mean, _ = np.loadtxt(os.path.join(_rundir(), "hed_alpha_modes.txt"))
        eout = float(np.loadtxt(os.path.join(_rundir(), "hed_alpha_eout.txt")))
        errs.append(abs(mean / exact - 1.0))
        print(f"### #293 outflow D={d} nx={nx}: mean {mean:.8f} exact {exact:.8f} "
              f"eout {eout:.8e}")
        # the tallied escape equals the energy lost from the box (volume 1 x 0.5 x 1)
        assert abs(eout / ((1.0 - mean) * 0.5) - 1.0) < 1e-9, "eout_alpha tally"
    if gate is not None:
        check_eout_history(_alpha_hist(), v, d, gate)
        eout_file = float(np.loadtxt(os.path.join(_rundir(), "hed_alpha_eout.txt")))
        assert abs(_alpha_hist()["eout_a"][-1] / eout_file - 1.0) < 1e-12, (
            "eout_a history column != the pgen's eout_alpha"
        )
    return exact, errs, common


def test_outflow_slab(tmp_path):
    """#293 outflow: a uniform E_a in a slab with Marshak vacuum walls at both x1 ends
    (no deposition, constant D, no interior limiter).  The wall flux is (v_a/2) E_w with
    E_w from a half-cell diffusive link to the boundary cell (second order).  Weak wall
    coupling (v/(2D) = 0.13) and strong coupling (v/(2D) = 2): the mean follows the
    continuum Robin series, error falling ~4x from 32 to 64 zones.  The same slab on the
    SMR mesh (coarse/fine faces inside, open walls outside) matches the series too, so
    the operator conserves energy across refinement with open walls.  The tallied escape
    equals the loss (bookkeeping), and the insulated default and reflect walls under
    outflow keep the mean exactly."""
    exact, errs, common = _outflow_errs(5.0, 0.2, (32, 64), gate=1e-3)
    assert 1.0 - exact > 0.05, "the walls should remove a few % of the alpha energy"
    assert errs[1] < 1e-3, f"outflow mean off the Robin solution by {errs[1]:.2e}"
    assert errs[1] < 0.5 * errs[0], f"outflow error does not fall with resolution: {errs}"
    exact, errs, _ = _outflow_errs(0.325, 0.2, (32, 64), gate=2e-3)
    assert 1.0 - exact > 0.1, "strong coupling should remove > 10%"
    assert errs[1] < 2e-3, f"strong-coupling mean off the Robin solution by {errs[1]:.2e}"
    assert 3.0 < errs[0] / errs[1] < 5.0, f"wall error not second order: {errs}"
    # SMR + outflow: walls in coarse cells (h = 1/64), refined patch in the middle
    deck = refined_deck(tmp_path, SMR_BLOCKS, "alpha_smr_out.athinput")
    smr = [c for c in common if not c.startswith("alpha/diff_coef")]
    mean, _ = _run_deck(deck, smr + ["alpha/diff_coef=0.325", "mesh/nx1=64",
                                     "alpha/boundary=outflow"])
    err_smr = abs(mean / exact - 1.0)
    print(f"### #293 outflow SMR D=0.325: mean {mean:.8f} exact {exact:.8f}")
    assert err_smr < 2e-3, f"SMR outflow mean off the Robin solution by {err_smr:.2e}"
    _run(common + ["mesh/nx1=64"])
    mean, _ = np.loadtxt(os.path.join(_rundir(), "hed_alpha_modes.txt"))
    assert abs(mean - 1.0) < 1e-12, "insulated walls must keep the alpha energy"
    # #349: insulated walls keep the pre-#349 history layout (no eout_a column)
    assert "eout_a" not in _alpha_hist(), "eout_a written without outflow walls"
    refl = [c for c in common if "_bc=" not in c]
    _run(refl + ["mesh/nx1=64", "mesh/ix1_bc=reflect", "mesh/ox1_bc=reflect",
                 "alpha/boundary=outflow"])
    mean, _ = np.loadtxt(os.path.join(_rundir(), "hed_alpha_modes.txt"))
    assert abs(mean - 1.0) < 1e-12, "reflect walls stay insulated under outflow"
