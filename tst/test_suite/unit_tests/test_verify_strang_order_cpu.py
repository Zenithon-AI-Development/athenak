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
sub-problems can give fractional orders, Sportisse 2000, JCP 161, 140; the measured
orders in the window are within 0.1 of an integer.)  Each gate is applied to every
pair in the window, not to a fit.

Legs:
  zpinch_strang -- ideal MHD (RK2) + coupled resistive B_phi (resb_couple_b0, RKL2,
      Meyer, Balsara & Aslam 2014, JCP 257, 594), both second order, Strang split, on
      the cyl_zpinch Gaussian channel (strang_order_zpinch.athinput).  Expect p = 2.
  zpinch_lie    -- the same with strang_split = false.  Expect p = 1.  This leg shows
      the method can tell the two orders apart on this problem.
  mrad_strang   -- ideal hydro (RK2) + grey FLD (RKL2) + the point-implicit grey
      matter-radiation coupling (backward Euler, #23) on the strang_coupling_test bump
      (strang_order_mrad.athinput).  The Strang chain is symmetric, but the coupling
      half steps are backward Euler (first order), so the stack is first order:
      expect p = 1.  The eiq and multigroup coupling tasks use the same backward-Euler
      half steps, so they are first order by construction (not measured here; see the
      docs/adr/0009 addendum).  If a
      second-order coupling solver is added, this leg fails: update the ADR and flip
      the gate.
"""

# Modules
import glob
import os

import numpy as np

import test_suite.testutils as testutils

_REPO = testutils._repo_root()
_ZP_DECK = os.path.join(_REPO, "inputs", "unit_tests", "strang_order_zpinch.athinput")
_MR_DECK = os.path.join(_REPO, "inputs", "unit_tests", "strang_order_mrad.athinput")

# the possible orders of a one-step splitting method are 1 and 2; 1.5 splits them
_ORDER_SPLIT = 1.5


def _final_tab(outdir):
    files = sorted(glob.glob(os.path.join(outdir, "tab", "*.00001.tab")))
    assert files, f"no final tab output in {outdir}"
    return np.loadtxt(files[-1])


def _run_zpinch(cfl, tag, extra):
    outdir = os.path.join(testutils.pgen_run_dir("cyl_zpinch"), "strang_order", tag)
    os.makedirs(outdir, exist_ok=True)
    ok = testutils.run_pgen(
        "cyl_zpinch",
        _ZP_DECK,
        args=["-d", outdir, f"time/cfl_number={cfl}"] + extra,
        threads=4,
    )
    assert ok, f"cyl_zpinch run {tag} failed"
    return _final_tab(outdir)


def _run_mrad(cfl, tag):
    outdir = os.path.join(
        testutils.unit_build_dir("strang_coupling_test"), "strang_order", tag
    )
    os.makedirs(outdir, exist_ok=True)
    ok = testutils.run_unit_test(
        "strang_coupling_test",
        input_file=_MR_DECK,
        args=["-d", outdir, f"time/cfl_number={cfl}"],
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


def test_mrad_strang_first_order():
    """hydro + grey FLD + backward-Euler coupling, Strang: first order (< 1.5)."""
    # window: cfl 0.1 and below.  From cfl 0.4 the observed order is 0.55 although
    # c chi_a dt/2 ~ 0.04 is not stiff; the cause is not known (a candidate: RKL2
    # stage-count changes with the Larsen limiter), tracked in #397
    cfls = [0.1, 0.05, 0.025, 0.0125]
    ref = _run_mrad(cfls[-1] / 8.0, "ref")
    runs = [_run_mrad(c, f"c{c}") for c in cfls]
    # tab columns: gid i x1v dens velx vely velz eint; all but vely/velz evolve
    errs, p = _orders(runs, ref, [3, 4, 7])
    print(f"### strang_order mrad cfl={cfls}\n errors=\n{errs}\n orders=\n{p}")
    assert np.all(errs > 0.0)
    assert np.all(p < _ORDER_SPLIT), (
        f"grey coupling stack reached second order ({p}): if the coupling solver was "
        "made second order, update docs/adr/0009 and flip this gate"
    )
    assert np.all(p > 0.5), f"grey coupling stack does not converge in dt: {p}"
