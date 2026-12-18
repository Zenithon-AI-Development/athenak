"""
Temporal order of the operator-split HED stack (#287, Strang study).

Oracle: Layer 2 -- self-consistency.  Each run is compared with an AthenaK run at 1/8
of the smallest dt (a control run); the expected orders come from splitting theory
(below).  Anchors: test_unit_rkl2_sts_cpu.py (RKL2 is second order) and
test_verify_strang_coupling_cpu.py (the coupling half steps are backward Euler).

Strang splitting, (1/2 B) . A . (1/2 B), is second order in dt when each sub-step is
solved to at least second order; the first-order Lie split A . B is first order
(Strang 1968, SIAM J. Numer. Anal. 5, 506; Hairer, Lubich & Wanner, Geometric Numerical
Integration, 2nd ed. 2006, sec. II.5; McLachlan & Quispel 2002, Acta Numerica 11, 341).
A sub-solver of order q < 2 caps the composition at order q: two backward-Euler half
steps leave a local error O(dt^2), so the global error is O(dt) (Hundsdorfer & Verwer,
Numerical Solution of Time-Dependent Advection-Diffusion-Reaction Equations, 2003,
sec. IV.1).

Method (both legs): one fixed grid, runs at cfl_number = c0, c0/2, c0/4, ... (dt is
proportional to cfl_number), and a reference run at a much smaller dt.  The spatial
error is the same in every run, so e(dt) = |u(dt) - u_ref| (L1 mean over cells) is the
temporal error, and p = log2(e(dt)/e(dt/2)) is the observed order.  The gates are the
midpoint 1.5 between the two integer orders (1 and 2) that the sub-solvers here can
give: an observed order above 1.5 is second order, below is first order.  (Stiff
sub-problems can give fractional orders, Sportisse 2000, JCP 161, 140; every leg here
is non-stiff, c chi dt/2 < 0.1, and stiff order reduction is not measured.)  Each gate
is applied to every pair in the window, not to a fit.

Legs:
  zpinch_strang -- ideal MHD (RK2) + coupled resistive B_phi (resb_couple_b0, RKL2,
      Meyer, Balsara & Aslam 2014, JCP 257, 594), both second order, Strang split, on
      the cyl_zpinch Gaussian channel (strang_order_zpinch.athinput).  Expect p = 2.
  zpinch_lie    -- the same with strang_split = false.  Expect p = 1.  This leg shows
      the method can tell the two orders apart on this problem.
  mrad_strang   -- ideal hydro (RK2) + grey FLD (RKL2) + the point-implicit grey
      matter-radiation coupling (#23) on the strang_coupling_test bump
      (strang_order_mrad.athinput), with the default strang_order = 1: the coupling
      half steps are one backward-Euler solve each (first order), so the stack is first
      order: expect p = 1.  The discriminator for the coupling rows.
  mrad_trbdf2   -- the same with strang_order = 2 (#397): the half steps are TR-BDF2
      (Bank et al. 1985, IEEE Trans. Electron Devices 32, 1992; Hosea & Shampine 1996,
      Appl. Numer. Math. 20, 21; utils/trbdf2.hpp), second order and L-stable.  Expect
      p = 2.
  preheat_*     -- the zpinch leg plus the HED laser preheat source (#235) over the whole
      run (strang_order_preheat.athinput).  strang_order = 1 applies the source once per
      step before the hyperbolic update (Lie placement): expect p = 1.  strang_order = 2
      applies [t, t+dt/2] before and [t+dt/2, t+dt] after it (symmetric): expect p = 2.
  eiq_*, mgfld_* -- the electron-ion exchange (eiq_coupling, #234) and the multigroup
      coupling (mgfld_coupling, #230) sub-steps, through the real driver on a uniform
      quiescent box (ei_equil_test, mgfld_coupling_test relax legs: the hydro and the
      transport are inert there, so the run integrates the exchange ODE only), ideal and
      tabulated_3t closures.  The quantity is T_e - T_i (eiq) or the matter temperature
      (mgfld) at the final time; the control run is at 1/8 of the smallest dt, as above.
      strang_order = 1: expect p = 1; strang_order = 2: expect p = 2.  A sub-step of
      order 2 inside the symmetric chain gives a second-order composition (Strang
      1968), which the mrad_trbdf2 and preheat legs measure on a moving flow.
  coupling_order_test -- the grey coupling half step on the faithful tabulated,
      opacity-local paths (the B1 electron path and the 1T EOS-aware path), called
      directly (src/pgen/unit_tests/coupling_order_test.cpp): order 2 with
      strang_order = 2, and L-stability on one step with c chi_a dt/2 ~ 1e6.

Why the first-order mrad leg reads below 1 at cfl 0.4 (#397; the #287 study quoted
0.55, which neither main nor the #399 merge commit df646d58 reproduces: both give 0.74
for the (0.4, 0.2) pair with this method).  The BE run's error is
e1(dt) = a dt - b dt^2 with the two terms of OPPOSITE sign: subtracting the TR-BDF2
run's (signed, per cell) error leaves a part that scales exactly as dt
(|d1 - d2|/cfl = 4.6e-4 .. 4.9e-4 over cfl 0.4 .. 0.025 for dens), the TR-BDF2 part
scales exactly as dt^2 (|d2|/cfl^2 = 3.0e-4 .. 3.3e-4), and the two are anti-aligned
(cosine -0.97 .. -0.996).  Then p(c, c/2) = log2(2 (1 - r c)/(1 - r c/2)), r = b/a =
0.68 for dens, which is 0.75 at c = 0.4 (measured 0.73-0.74) and -> 1 as c -> 0.  The
coupling is not stiff there (c chi_a dt/2 ~ 0.04), and the RKL2 stage count and the
#255 guard play no part: the TR-BDF2 run is second order (1.93) from the same cfl 0.4.
So the low reading is a pre-asymptotic cancellation between the first-order coupling
error and the second-order rest of the stack, not a defect.
"""

# Modules
import glob
import os
import re
import subprocess

import numpy as np

import test_suite.testutils as testutils

_REPO = testutils._repo_root()
_ZP_DECK = os.path.join(_REPO, "inputs", "unit_tests", "strang_order_zpinch.athinput")
_MR_DECK = os.path.join(_REPO, "inputs", "unit_tests", "strang_order_mrad.athinput")
_PH_DECK = os.path.join(_REPO, "inputs", "unit_tests", "strang_order_preheat.athinput")
_TABLE = os.path.join(_REPO, "inputs", "ionmix", "al-imx-004.cn4")

# the possible orders of a one-step splitting method are 1 and 2; 1.5 splits them
_ORDER_SPLIT = 1.5


def _final_tab(outdir):
    files = sorted(glob.glob(os.path.join(outdir, "tab", "*.00001.tab")))
    assert files, f"no final tab output in {outdir}"
    return np.loadtxt(files[-1])


def _run_zpinch(cfl, tag, extra, deck=_ZP_DECK):
    outdir = os.path.join(testutils.pgen_run_dir("cyl_zpinch"), "strang_order", tag)
    os.makedirs(outdir, exist_ok=True)
    ok = testutils.run_pgen(
        "cyl_zpinch",
        deck,
        args=["-d", outdir, f"time/cfl_number={cfl}"] + extra,
        threads=4,
    )
    assert ok, f"cyl_zpinch run {tag} failed"
    return _final_tab(outdir)


def _run_mrad(cfl, tag, order=1):
    outdir = os.path.join(
        testutils.unit_build_dir("strang_coupling_test"), "strang_order", tag
    )
    os.makedirs(outdir, exist_ok=True)
    ok = testutils.run_unit_test(
        "strang_coupling_test",
        input_file=_MR_DECK,
        args=["-d", outdir, f"time/cfl_number={cfl}", f"mhd/strang_order={order}"],
        threads=4,
    )
    assert ok, f"strang_coupling_test run {tag} failed (energy check or run error)"
    return _final_tab(outdir)


def _orders(runs, ref, cols):
    """L1 temporal errors vs the reference and the observed orders between halvings."""
    errs = np.array([np.mean(np.abs(r[:, cols] - ref[:, cols]), axis=0) for r in runs])
    return errs, np.log2(errs[:-1] / errs[1:])


def _zpinch_orders(strang):
    extra = [] if strang else ["mhd/strang_split=false"]
    name = "strang" if strang else "lie"
    cfls = [0.4, 0.2, 0.1, 0.05]
    # reference: 8x below the smallest dt, so its own error is 1/64 (order 2) or 1/8
    # (order 1) of the smallest run's.  This biases the finest-pair order up by ~0.02
    # (order 2) or to log2((2-1/8)/(1-1/8)) = 1.10 (order 1); both far from 1.5
    ref = _run_zpinch(cfls[-1] / 8.0, f"{name}_ref", extra)
    runs = [_run_zpinch(c, f"{name}_{c}", extra) for c in cfls]
    # tab columns: gid i x1v dens velx vely velz eint bcc1 bcc2 bcc3; the fields that
    # evolve in this 1-D (r) problem are dens, velx, eint, bcc2 (B_phi)
    errs, p = _orders(runs, ref, [3, 4, 7, 9])
    print(f"### strang_order zpinch[{name}] cfl={cfls}\n errors=\n{errs}\n orders=\n{p}")
    return errs, p


def test_zpinch_strang_second_order():
    """hydro + coupled resb, Strang: every observed order > 1.5 (second order)."""
    errs, p = _zpinch_orders(True)
    assert np.all(errs > 0.0), "a run matched the reference exactly: no dt dependence"
    assert np.all(p > _ORDER_SPLIT), f"Strang hydro+resb is not second order: {p}"


def test_zpinch_lie_first_order():
    """The discriminator: the same problem Lie-split is first order (< 1.5)."""
    errs, p = _zpinch_orders(False)
    assert np.all(errs > 0.0)
    assert np.all(p < _ORDER_SPLIT), f"Lie hydro+resb is not first order: {p}"
    assert np.all(p > 0.5), f"Lie hydro+resb does not converge in dt: {p}"


def _mrad_orders(order, cfls):
    ref = _run_mrad(cfls[-1] / 8.0, f"o{order}_ref", order)
    runs = [_run_mrad(c, f"o{order}_c{c}", order) for c in cfls]
    # tab columns: gid i x1v dens velx vely velz eint; all but vely/velz evolve
    errs, p = _orders(runs, ref, [3, 4, 7])
    print(f"### strang_order mrad[{order}] cfl={cfls}\n errors=\n{errs}\n orders=\n{p}")
    assert np.all(errs > 0.0)
    return p


def test_mrad_strang_first_order():
    """hydro + grey FLD + backward-Euler coupling, Strang: first order (< 1.5)."""
    # window: cfl 0.1 and below.  From cfl 0.4 the observed order is lower (0.74) by a
    # pre-asymptotic cancellation of the first- and second-order errors (module
    # docstring), so the window starts where the first-order term dominates.
    p = _mrad_orders(1, [0.1, 0.05, 0.025, 0.0125])
    assert np.all(p < _ORDER_SPLIT), (
        f"grey coupling stack (strang_order = 1) reached second order ({p}): the "
        "default coupling half step is meant to be backward Euler"
    )
    assert np.all(p > 0.5), f"grey coupling stack does not converge in dt: {p}"


def test_mrad_strang_trbdf2_second_order():
    """#397: the same stack with TR-BDF2 coupling half steps: second order (> 1.5)."""
    p = _mrad_orders(2, [0.4, 0.2, 0.1, 0.05])
    assert np.all(p > _ORDER_SPLIT), f"TR-BDF2 grey coupling stack: orders {p}"


def _preheat_orders(order):
    cfls = [0.4, 0.2, 0.1, 0.05]
    extra = [f"mhd/strang_order={order}"]
    ref = _run_zpinch(cfls[-1] / 8.0, f"ph{order}_ref", extra, _PH_DECK)
    runs = [_run_zpinch(c, f"ph{order}_{c}", extra, _PH_DECK) for c in cfls]
    errs, p = _orders(runs, ref, [3, 4, 7, 9])
    print(f"### strang_order preheat[{order}] cfl={cfls}\n errors=\n{errs}")
    print(f" orders=\n{p}")
    assert np.all(errs > 0.0)
    return p


def test_preheat_lie_placement_first_order():
    """HED preheat applied once per step before the hydro (strang_order = 1): p = 1."""
    p = _preheat_orders(1)
    assert np.all(p < _ORDER_SPLIT) and np.all(p > 0.5), f"orders {p}"


def test_preheat_symmetric_second_order():
    """#397: HED preheat split half before / half after the hydro: p = 2."""
    p = _preheat_orders(2)
    assert np.all(p > _ORDER_SPLIT), f"symmetric preheat split: orders {p}"


# ---- exchange sub-steps through the driver on a uniform box (eiq, mgfld) ----

_NUM = r"([-+0-9.eE]+)"
# structural checks of ei_equil_test / mgfld_coupling_test that hold at any dt (their
# oracle-accuracy checks do not, see _ode_value)
_STRUCT = [
    "state stays finite",
    "run stays finite",
    "E unchanged per cell",
    "tabulated: T_e - T_i shrinks",
    "sum_g E_g + E conserved per cell (< 1e-9)",
    "e_ion unchanged",
    "e_ele unchanged",
]


def _ode_value(name, args, exe=None):
    """Run the built unit-test binary; return the summary quantity of its oracle line:
    T_e - T_i (ei_equil_test) or the matter temperature T (mgfld_coupling_test).  The
    pgens' oracle-accuracy checks are not the gate here (their tolerances assume the
    default step, and the coarse runs here are far coarser), so the exit code is not
    asserted; the structural checks (finite state, energy conserved, the other species
    untouched, the gap shrinks without crossing) must pass in every run (_STRUCT)."""
    if exe is None:
        exe = os.path.join(testutils.unit_build_dir(name), "src", "athena")
    deck = os.path.join(_REPO, "inputs", "unit_tests", f"{name}.athinput")
    out = subprocess.run(
        [exe, "-i", deck] + args,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
        cwd=_REPO,
    ).stdout
    for what in _STRUCT:
        assert f"[FAIL] {what}" not in out, f"{name} {args}: [FAIL] {what}"
    if name == "ei_equil_test":
        m = re.search(
            r"Te=" + _NUM + " Ti=" + _NUM + " oracle Te=" + _NUM + " Ti=" + _NUM, out
        )
        assert m, f"{name}: no summary line\n{out[-2000:]}"
        return float(m.group(1)) - float(m.group(2))
    m = re.search(r"\] e0=.* T=" + _NUM + " oracle T=", out)
    assert m, f"{name}: no summary line\n{out[-2000:]}"
    return float(m.group(1))


def _ode_orders(name, args, order, cfl0=0.8, exe=None):
    if exe is None:
        # build once (the run's own checks are irrelevant here), then run the binary
        testutils.run_unit_test(name, args=args + ["time/nlim=1"])
    cfls = [cfl0 / 2**n for n in range(4)]
    extra = args + [f"mhd/strang_order={order}"]
    ref = _ode_value(name, extra + [f"time/cfl_number={cfls[-1] / 8.0}"], exe)
    errs = np.array(
        [
            abs(_ode_value(name, extra + [f"time/cfl_number={c}"], exe) - ref)
            for c in cfls
        ]
    )
    p = np.log2(errs[:-1] / errs[1:])
    print(f"### strang_order {name}[{order}] {args} errors={errs} orders={p}")
    assert np.all(errs > 0.0)
    return p


_EIQ_TAB = [
    "problem/check=tabrate",
    "mhd/eos=tabulated_3t",
    f"mhd/eos_table={_TABLE}",
    "mhd/eiq_lnlam=0.0",  # Lee-More Coulomb log: K depends on T_e, T_i and Zbar
    "problem/rho0=1.0e-6",
    "problem/Te0=1000.0",
    "problem/Ti0=500.0",
    "units/density_cgs=2.7",
    "units/length_cgs=0.1",
    "units/velocity_cgs=1.0e8",
    "mesh/x1max=8.0",  # 36 .. 284 steps over the window
    "time/tlim=100.0",
]
_MG_OPAC = "mhd/mgfld_opacity_file=" + os.path.join(
    _REPO, "inputs", "radiation_fld", "multigroup_opacity.cn4"
)
_MG_IDEAL = [_MG_OPAC, "problem/check=relax", "mesh/x1max=0.1"]  # 8 .. 58 steps
_MG_TAB = [
    _MG_OPAC,
    "problem/check=relax",
    "mhd/eos=tabulated_3t",
    f"mhd/eos_table={_TABLE}",
    "mhd/mgfld_eos_aware=true",
    "mhd/mgfld_kboltz=1.0",
    "problem/rho0=1.0e-3",
    "problem/Te0=30.0",
    "problem/Ti0=30.0",
    "problem/er0=1.0e-5",
    "mhd/mgfld_arad=1.0e-12",
    "mesh/x1max=1.0e-4",  # 11 .. 86 steps
    "time/tlim=0.3",
]
_ODE_LEGS = {
    "eiq_ideal": ("ei_equil_test", ["problem/check=relax"]),
    "eiq_tab": ("ei_equil_test", _EIQ_TAB),
    "mgfld_ideal": ("mgfld_coupling_test", _MG_IDEAL),
    "mgfld_tab": ("mgfld_coupling_test", _MG_TAB),
}


def _check_ode(leg, order, exe=None):
    name, args = _ODE_LEGS[leg]
    p = _ode_orders(name, args, order, exe=exe)
    if order == 2:
        assert np.all(p > _ORDER_SPLIT), f"{leg} TR-BDF2: orders {p}"
    else:
        assert np.all(p < _ORDER_SPLIT) and np.all(p > 0.5), f"{leg} BE: orders {p}"


def test_eiq_ideal_orders():
    """e-i exchange, ideal EOS, Spitzer rate: BE p = 1, TR-BDF2 p = 2."""
    _check_ode("eiq_ideal", 1)
    _check_ode("eiq_ideal", 2)


def test_eiq_tabulated_orders():
    """e-i exchange, tabulated_3t Al, Lee-More rate: BE p = 1, TR-BDF2 p = 2."""
    _check_ode("eiq_tab", 1)
    _check_ode("eiq_tab", 2)


def test_mgfld_ideal_orders():
    """Multigroup coupling, ideal closure (arrowhead): BE p = 1, TR-BDF2 p = 2."""
    _check_ode("mgfld_ideal", 1)
    _check_ode("mgfld_ideal", 2)


def test_mgfld_tabulated_orders():
    """Multigroup coupling, tabulated_3t electrons: BE p = 1, TR-BDF2 p = 2."""
    _check_ode("mgfld_tab", 1)
    _check_ode("mgfld_tab", 2)


# ---- the grey half step on the faithful tabulated, opacity-local paths ----


def _co(args):
    ok = testutils.run_unit_test(
        "coupling_order_test", args=[f"mhd/eos_table={_TABLE}"] + args
    )
    assert ok, f"coupling_order_test {args} reported a failing check"


def test_grey_table_electron_trbdf2_order():
    """B1 path (mrad_ele_energy, EOS-aware, opacity-local): TR-BDF2 p = 2."""
    _co(["mhd/mrad_ele_energy=true", "mhd/strang_order=2", "problem/expect=2"])


def test_grey_table_gas_orders():
    """1T EOS-aware, opacity-local path: BE p = 1, TR-BDF2 p = 2."""
    _co(["mhd/mrad_ele_energy=false", "mhd/strang_order=1", "problem/expect=1"])
    _co(["mhd/mrad_ele_energy=false", "mhd/strang_order=2", "problem/expect=2"])


def test_grey_trbdf2_stiff_l_stable():
    """One stiff half step (c chi_a dt/2 ~ 1e6): the TR-BDF2 result (not the BE
    fallback), at equilibrium (|R| << 1, where Crank-Nicolson gives |R| -> 1),
    positive and conserved."""
    _co(["mhd/mrad_ele_energy=true", "mhd/strang_order=2", "problem/check=stiff"])
    _co(["mhd/mrad_ele_energy=false", "mhd/strang_order=2", "problem/check=stiff"])
    # strong contrast (E_r = 50 a T_e^4): chi_a changes by a large factor over the
    # step, where a plain fixed-point opacity iteration does not converge; the
    # bracketed stage solve must still give the TR-BDF2 step
    _co(["mhd/mrad_ele_energy=true", "mhd/strang_order=2", "problem/check=stiff",
         "problem/er_ratio=50.0"])
