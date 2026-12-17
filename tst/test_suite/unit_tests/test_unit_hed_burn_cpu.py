"""
Thermonuclear burn source (issue #239; Ellison et al. 2025 sec. 2.1.1, 3.5, 3.6).

Builds src/pgen/unit_tests/hed_burn_test.cpp: a static, uniform, field-free cylinder of
hot fuel in a closed box burns with the <burn> block on.  The pgen's finalize hook checks
bosch_hale::Reactivity against the published Bosch-Hale table (UWFDM-1268 Table 6) and
the NRL formulary, and the closed-box energy identity.  This wrapper integrates the same
0-D burn INDEPENDENTLY (its own Bosch-Hale transcription, RK4 in time) and compares the
history columns (yield_n, ndot, edep_tn, bw_Ti, bw_p, bw_rho):

  * dt_ideal  : equimolar DT, all energy to the single-fluid gas (f_ele = 0);
  * dd_3t     : pure D, both branches, f_ele = 0.6 on the ideal 3T track (ele_pdv):
                T_i follows e_ion = e_int - e_ele, which gains only 40% of the burn;
  * dt_tracer : DT with a fuel-tracer mass fraction 0.5 (rate x 1/4);
  * d_fraction: D-rich mix x_d = 0.8 (D-T and both D-D branches at once).

Equimolar DT also carries the D-D reactions (x_d^2/2 weight); T-T is neglected.

Oracle: Layer 1 -- analytic.  Published reactivity tables plus an independent 0-D
ODE integration of de/dt = n^2 <sigma v>(T_i) Q_charged.
"""

import math
import os

import numpy as np

import test_suite.testutils as testutils

AMU = 1.66053907e-24
MEV = 1.602176634e-6
KEV = 1.602176634e-9
GAMMA = 5.0 / 3.0
LEN, RHO_U, VEL = 0.01, 1.0, 1.0e7
T_U = LEN / VEL                     # 1 ns
P_U = RHO_U * VEL**2                # erg/cc per code pressure
DPHI, LZ, X1MAX = 0.5, 1.0, 1.0

BH = {  # Bosch & Hale (1992) Table VII
    "dt": (34.3827, 1124656.0, 1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3,
           1.35000e-2, -1.06750e-4, 1.36600e-5),
    "ddn": (31.3970, 937814.0, 5.43360e-12, 5.85778e-3, 7.68222e-3, 0.0,
            -2.96400e-6, 0.0, 0.0),
    "ddp": (31.3970, 937814.0, 5.65718e-12, 3.41267e-3, 1.99167e-3, 0.0,
            1.05060e-5, 0.0, 0.0),
}


def sigv(r, t):
    bg, mrc2, c1, c2, c3, c4, c5, c6, c7 = BH[r]
    th = t / (1 - t * (c2 + t * (c4 + t * c6)) / (1 + t * (c3 + t * (c5 + t * c7))))
    xi = (bg * bg / (4 * th)) ** (1.0 / 3.0)
    return c1 * th * math.sqrt(xi / (mrc2 * t**3)) * math.exp(-3 * xi)


def ion_mass(xd):
    return (xd * 2.01410 + (1.0 - xd) * 3.01605) * AMU


# Charged-product energies [MeV] from the NRL Plasma Formulary fusion table:
#   D + T -> He4 (3.5) + n (14.1);  D + D -> He3 (0.82) + n (2.45);
#   D + D -> T (1.01) + p (3.02).  DT alpha: total Q 17.59 MeV minus the 14.07 MeV
#   neutron (the formulary's rounded 3.5 / 14.1 split).
Q_DT = 17.59 - 14.07
Q_DDN = 0.82
Q_DDP = 1.01 + 3.02


def oracle(xd, rho, p0, fele0, f_ele, ffuel, tlim, times):
    """0-D burn of a D/T fuel with deuterium atom fraction xd: returns yield, ndot, edep,
    bw_Ti, bw_p, bw_rho at `times` (per full 2 pi turn of the box)."""
    m = ion_mass(xd)
    kfac = P_U * m / (RHO_U * KEV)           # ideal_t_kev
    n = ffuel * rho * RHO_U / m
    vol = math.pi * X1MAX**2 * LZ * LEN**3   # full-turn box volume [cc]

    def rates(eint, eele):
        ti = kfac * (GAMMA - 1.0) * (eint - eele) / rho
        nd, nt = xd * n, (1.0 - xd) * n
        r_dt = nd * nt * sigv("dt", ti)
        r_ddn = 0.5 * nd * nd * sigv("ddn", ti)
        r_ddp = 0.5 * nd * nd * sigv("ddp", ti)
        rn = r_dt + r_ddn
        pc = (r_dt * Q_DT + r_ddn * Q_DDN + r_ddp * Q_DDP) * MEV
        return ti, rn, pc * T_U / P_U       # code energy density per code time

    def f(y):
        # y = [eint, eele, Y, W_ti, W_p, W_rho, edep]
        ti, rn, q = rates(y[0], y[1])
        ndot = rn * vol                      # neutrons / s
        dn = ndot * T_U                      # neutrons per code time
        return np.array([q, f_ele * q, dn, dn * ti, dn * (GAMMA - 1) * y[0],
                         dn * rho, q * math.pi * X1MAX**2 * LZ])

    eint0 = p0 / (GAMMA - 1.0)
    y = np.array([eint0, fele0 * eint0, 0, 0, 0, 0, 0], dtype=float)
    out, t, h = [], 0.0, tlim / 20000.0
    for tt in times:
        while t < tt - 1e-15:
            hh = min(h, tt - t)
            k1 = f(y)
            k2 = f(y + 0.5 * hh * k1)
            k3 = f(y + 0.5 * hh * k2)
            k4 = f(y + hh * k3)
            y = y + hh / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += hh
        ti, rn, q = rates(y[0], y[1])
        w = y[2] if y[2] > 0 else 1.0
        out.append((y[2], rn * vol, y[6], y[3] / w, y[4] / w, y[5] / w))
    return np.array(out), kfac


def _hst_path():
    return os.path.join(testutils.unit_build_dir("hed_burn_test"), "src",
                        "hed_burn_test.user.hst")


def _read_hst():
    path = _hst_path()
    with open(path) as fh:
        lines = fh.readlines()
    hdr = [ln for ln in lines if ln.startswith("#")][-1]
    names = [c.split("=")[1] for c in hdr.strip("# \n").split()]
    data = np.loadtxt([ln for ln in lines if not ln.startswith("#")], ndmin=2)
    return {nm: data[:, k] for k, nm in enumerate(names)}


def _leg(fuel, p0, f_ele=0.0, fele0=0.0, ffuel=1.0, tlim=0.05, xd=None, extra=None):
    if xd is None:
        xd = 0.5 if fuel == "dt" else 1.0
    kfac = P_U * ion_mass(xd) / (RHO_U * KEV)
    args = [f"burn/fuel={fuel}", f"burn/ideal_t_kev={kfac!r}", f"burn/f_ele={f_ele}",
            f"burn/d_fraction={xd!r}",
            f"problem/p0={p0}", f"problem/fele0={fele0}", f"problem/fuel_frac={ffuel}",
            f"time/tlim={tlim}", f"output1/dt={tlim / 10.0}"] + (extra or [])
    if os.path.exists(_hst_path()):   # AthenaK appends to an existing history file
        os.remove(_hst_path())
    assert testutils.run_unit_test("hed_burn_test", args=args), (
        f"hed_burn_test {fuel} leg failed (see test log)"
    )
    h = _read_hst()
    ref, _ = oracle(xd, 1.0, p0, fele0, f_ele, ffuel, tlim, h["time"])
    devs = {}
    for k, c in enumerate(COLS):
        got, exp = h[c][1:], ref[1:, k]
        devs[c] = float(np.max(np.abs(got / exp - 1.0)))
    return devs


COLS = ["yield_n", "ndot", "edep_tn", "bw_Ti", "bw_p", "bw_rho"]


def _check(devs, label):
    # The burn is Lie-split, T_i frozen over each CFL step: first-order in dt.  At
    # cfl 0.05 the splitting error is < 2e-3 for a few-% temperature rise per run
    # (ndot is the rate at the START of the last step, so it lags by one step).
    for c, d in devs.items():
        assert d < 2.0e-3, f"{label} {c}: max rel dev {d:.3e} from the 0-D ODE"


def test_dt_ideal():
    """Equimolar DT, ~8 keV, 1 g/cc: yield, power, burn-weighted means vs the ODE."""
    fine = _leg("dt", p0=30.0, tlim=0.05)
    _check(fine, "dt_ideal")
    # the residual IS the first-order splitting error: halving the step halves it
    coarse = _leg("dt", p0=30.0, tlim=0.05, extra=["time/cfl_number=0.1"])
    for c in ("yield_n", "ndot", "bw_Ti"):
        ratio = coarse[c] / fine[c]
        assert 1.8 < ratio < 2.2, f"dt_ideal {c}: error ratio {ratio:.3f} not first order"


def test_dd_3t():
    """Pure D, both branches, f_ele=0.6 on the ideal 3T track (ele_pdv)."""
    _check(_leg("dd", p0=40.0, f_ele=0.6, fele0=0.5, tlim=1.0,
                extra=["mhd/nscalars=1", "mhd/ele_pdv=true"]), "dd_3t")


def test_dt_tracer():
    """DT with fuel-tracer mass fraction 0.5 in scalar 0 (rate x 1/4)."""
    _check(_leg("dt", p0=30.0, ffuel=0.5, tlim=0.05,
                extra=["mhd/nscalars=1", "burn/fuel_scalar=0"]), "dt_tracer")


def test_d_fraction():
    """D-rich D/T mix (x_d = 0.8): D-T plus both D-D branches together."""
    _check(_leg("dt", p0=30.0, xd=0.8, tlim=0.05), "d_fraction")


def test_tabulated_dd():
    """eos=tabulated_3t (IONMIX D): T_i from the table's cached ion temperature (eV).

    Cartesian periodic box (uniform state is exactly static there), T_i = 5 keV, run
    for 0.01 ns: the heating time is ~100 ns, so the yield equals the closed form
    (x_d n)^2/2 <sv>_ddn(5 keV) V t to ~1e-4.
    """
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "DD-006-imx.cn4")
    tlim = 0.01
    if os.path.exists(_hst_path()):
        os.remove(_hst_path())
    assert testutils.run_unit_test("hed_burn_test", args=[
        "mhd/eos=tabulated_3t", f"mhd/eos_table={table}", "mhd/rsolver=llf",
        "mhd/nscalars=1", "coord/system=cartesian",
        "mesh/ix1_bc=periodic", "mesh/ox1_bc=periodic",
        "burn/fuel=dd", "burn/d_fraction=1.0", "burn/f_ele=1.0",
        "problem/t0_ev=5000.0", f"time/tlim={tlim}", f"output1/dt={tlim / 4.0}",
    ]), "hed_burn_test tabulated leg failed (see test log)"
    h = _read_hst()
    n = 1.0 * RHO_U / ion_mass(1.0)
    vol = 1.0 * DPHI * LZ * LEN**3          # Cartesian box, code volume 1 x 0.5 x 1
    rate = 0.5 * n * n * sigv("ddn", 5.0)
    expect = rate * vol * h["time"][1:] * T_U
    rel = np.max(np.abs(h["yield_n"][1:] / expect - 1.0))
    assert rel < 1.0e-3, f"tabulated DD yield off the closed form by {rel:.3e}"
    assert np.max(np.abs(h["bw_Ti"][1:] / 5.0 - 1.0)) < 1.0e-3, "bw_Ti != 5 keV"


# Bosch-Hale (1992) Table VIII values as reproduced in UWFDM-1268 Table 6 [cm^3/s]
UWFDM = {
    1.0: (6.86e-21, 9.93e-23, 1.02e-22), 2.0: (2.98e-19, 3.11e-21, 3.15e-21),
    5.0: (1.37e-17, 9.13e-20, 9.02e-20), 10.0: (1.14e-16, 6.02e-19, 5.78e-19),
    20.0: (4.33e-16, 2.60e-18, 2.40e-18), 50.0: (8.65e-16, 1.13e-17, 9.84e-18),
    100.0: (8.45e-16, 2.68e-17, 2.24e-17),
}


def test_oracle_reactivity_table():
    """The wrapper's own Bosch-Hale transcription matches the published table."""
    for t, vals in UWFDM.items():
        for r, v in zip(("dt", "ddn", "ddp"), vals):
            assert abs(sigv(r, t) / v - 1.0) < 5e-3, f"oracle sigv {r} at {t} keV"


def profile_oracle(xd, p0, slope, nx, tlim):
    """Yield and Eq. 24 averages at small t for the isobaric profile, by cell
    quadrature (T frozen: the run is short enough that heating is < 1e-3)."""
    kfac = P_U * ion_mass(xd) / (RHO_U * KEV)
    dx = X1MAX / nx
    r = (np.arange(nx) + 0.5) * dx
    vol = 0.5 * ((r + 0.5 * dx) ** 2 - (r - 0.5 * dx) ** 2) * 2 * math.pi * LZ
    rho = 1.0 + slope * r * r
    ti = kfac * p0 / rho                        # (gamma-1) e/rho = p/rho
    n = rho * RHO_U / ion_mass(xd)
    nd, nt = xd * n, (1 - xd) * n
    rn = np.array([a * b * sigv("dt", t) + 0.5 * a * a * sigv("ddn", t)
                   for a, b, t in zip(nd, nt, ti)])
    w = rn * vol * LEN**3
    return (w.sum() * tlim * T_U, (w * ti).sum() / w.sum(),
            (w * p0).sum() / w.sum(), (w * rho).sum() / w.sum())


def _profile_check(h, nx, tlim):
    y, ti, p, rho = profile_oracle(0.5, 30.0, 4.0, nx, tlim)
    k = -1
    assert abs(h["yield_n"][k] / y - 1.0) < 2e-3, "profile yield"
    assert abs(h["bw_Ti"][k] / ti - 1.0) < 1e-3, "profile bw_Ti (Eq. 24)"
    assert abs(h["bw_p"][k] / p - 1.0) < 1e-3, "profile bw_p (Eq. 24)"
    assert abs(h["bw_rho"][k] / rho - 1.0) < 1e-3, "profile bw_rho (Eq. 24)"
    # the weighting is not trivial here: bw_rho differs from the volume mean of rho
    assert abs(h["bw_rho"][k] - (1.0 + 4.0 * 0.5)) > 0.05


PROFILE_ARGS = ["burn/fuel=dt", "problem/p0=30.0", "problem/rho_slope=4.0",
                "time/tlim=0.002", "output1/dt=0.002", "meshblock/nx1=4"]


def test_profile_weighting():
    """Isobaric radial profile on 4 MeshBlocks: Eq. 24 averages vs cell quadrature."""
    kfac = P_U * ion_mass(0.5) / (RHO_U * KEV)
    if os.path.exists(_hst_path()):
        os.remove(_hst_path())
    assert testutils.run_unit_test("hed_burn_test", args=PROFILE_ARGS + [
        f"burn/ideal_t_kev={kfac!r}"]), "profile leg failed"
    _profile_check(_read_hst(), 16, 0.002)
