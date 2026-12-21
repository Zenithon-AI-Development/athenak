"""
OutputErrors L1 norms and the pdf output use the true cell volume (#405).

Builds src/pgen/unit_tests/cell_volume_weight_test.cpp.  The pgen puts a radial
two-state field in u0 (rho_in for r < r_s, rho_out outside, r_s on a cell face) and an
offset copy in u1 (rho by drho and B_z by dbz inside r_s, M3 by dm3 everywhere), then
calls ProblemGenerator::OutputErrors; nlim = 0, so the two pdf outputs (volume- and
mass-weighted, density bins [0,1) [1,2) [2,3)) bin the same t = 0 state.  Legs:

  * hydro, cylindrical (r,phi,z) annular sector r in [0.5,1.5], phi in [0,pi/2],
    z in [0,1];
  * MHD, the (r,z) mode (nx2 = 1, dphi = 2 pi) of a solid cylinder r in [0,1], z in [0,2];
  * hydro, the same deck with coord/system=cartesian (regression: unchanged weights);
  * MHD (r,z) with adaptive refinement enabled but never triggered (the pdf copied
    max_nmb_per_rank blocks into a buffer of the pack's size and aborted);
  * MHD (r,z) with an isothermal EOS and a uniform B_r offset dbr = 0.5, the largest
    |du| (#423: the MHD L-infty read the_array[IEN+n] for the B components, which with
    no energy column skips B1, so L-infty came out max(drho, dm3, dbz)/N = 0.25/N, not
    dbr/N = 0.5/N).
  * MHD (r,z) with eos = tabulated_3t (IONMIX Al table, nscalars = 1) and an energy
    offset de = 0.75, the largest |du|, plus dbr = 0.5 (#445: OutputErrors chose the
    energy column and the B offset from is_ideal, which is false for tabulated_3t
    although it has an energy equation (nmhd = 5); the E error was dropped, B1..B3 sat
    in slots 4..6 under shifted header names, and L-infty was dbr/N, not de/N).

r_s lies on a cell face inside a MeshBlock (r_s = 0.75 in the annulus, 0.25 in the
cylinder; 2 MeshBlocks along r), so the checks see how the volume is spread over the
cells of a block, not only block totals.  Before #405 both used dx1*dx2*dx3: in the
annulus d_L1 was drho (r_s - r1)/(r2 - r1) = 0.25 drho instead of 0.15625 drho, and the
pdf bins held dr-weighted, not r dr-weighted, volumes (in the (r,z) cylinder 1/4 vs 1/16
of the volume inside r_s); the (r,z) pdf aborted outright (buffer padded in the collapsed
phi direction).

Oracle: Layer 1 -- analytic.  With V(a,b) = 1/2 (b^2 - a^2) dphi Lz (Cartesian:
(b - a) Ly Lz), the exact values are
  d_L1 = drho V(r1,r_s)/V(r1,r2),  M3_L1 = dm3,  E_L1 = de,  B1_L1 = dbr,
  B3_L1 = dbz V(r1,r_s)/V(r1,r2),
  other L1 columns 0,  RMS-L1 = sqrt(sum L1^2),
  L-infty = max |du| / N (N cells; its pre-#405 definition max |du| dx1 dx2 dx3 / (Lx1 Lx2
  Lx3), kept so an error on the axis is not shrunk by the small axis-cell volume),
  volume pdf: bin [0,1) = V(r_s,r2), bin [2,3) = V(r1,r_s), other bins 0;
  mass pdf: the same times rho_out and rho_in.
Tolerances: the -errs.dat row is printed with %e (7 significant digits), so those
columns are compared to rtol 1e-6 (the print resolution, 5e-7 relative); the pdf rows
are printed with %24.16e and compared to rtol 1e-12 (round-off of a sum of ~1e3 terms,
N eps ~ 2e-13).  The MPI leg is test_unit_cell_volume_weight_mpicpu.py, the GPU leg
test_unit_cell_volume_weight_gpu.py.
"""

import glob
import os

import numpy as np

import test_suite.testutils as testutils

NAME = "cell_volume_weight_test"
HYDRO = "cell_volume_weight_test"
MHD_RZ_AMR = "cell_volume_weight_amr_test"
MHD_RZ = "cell_volume_weight_mhd_rz_test"
RTOL_ERRS = 1.0e-6
RTOL_PDF = 1.0e-12

# deck values (inputs/unit_tests/<deck>.athinput); typed here, not read back
LEGS = {
    "hydro_cyl": dict(deck=HYDRO, mhd=False, cyl=True, r1=0.5, r2=1.5, nx1=32,
                      lphi=np.pi / 2, nx2=8, lz=1.0, nx3=4, r_s=0.75),
    "hydro_cart": dict(deck=HYDRO, mhd=False, cyl=False, r1=0.5, r2=1.5, nx1=32,
                       lphi=np.pi / 2, nx2=8, lz=1.0, nx3=4, r_s=0.75),
    "mhd_rz_amr": dict(deck=MHD_RZ_AMR, mhd=True, cyl=True, r1=0.0, r2=1.0, nx1=32,
                       lphi=2.0 * np.pi, nx2=1, lz=2.0, nx3=8, r_s=0.25),
    "mhd_rz": dict(deck=MHD_RZ, mhd=True, cyl=True, r1=0.0, r2=1.0, nx1=32,
                   lphi=2.0 * np.pi, nx2=1, lz=2.0, nx3=8, r_s=0.25),
    # #423: isothermal MHD (no energy column, so the B columns start at index 4) with a
    # B_r offset dbr larger than every other |du|; L-infty must be dbr/N
    "mhd_rz_iso": dict(deck=MHD_RZ, mhd=True, cyl=True, r1=0.0, r2=1.0, nx1=32,
                       lphi=2.0 * np.pi, nx2=1, lz=2.0, nx3=8, r_s=0.25, iso=True,
                       dbr=0.5),
    # #445: tabulated 3T EOS (is_ideal = false, but nmhd = 5): the energy column must be
    # present and hold de; B in slots 5..7.  de is the largest |du|, so L-infty = de/N.
    "mhd_rz_tab3t": dict(deck=MHD_RZ, mhd=True, cyl=True, r1=0.0, r2=1.0, nx1=32,
                         lphi=2.0 * np.pi, nx2=1, lz=2.0, nx3=8, r_s=0.25, tab3t=True,
                         dbr=0.5, de=0.75),
}
# legs every runner (CPU, MPI, GPU) executes
ALL_LEGS = ("hydro_cyl", "mhd_rz_amr", "mhd_rz", "mhd_rz_iso", "mhd_rz_tab3t",
            "hydro_cart")
EOS_TABLE = os.path.join("inputs", "ionmix", "al-imx-004.cn4")

RHO_IN, RHO_OUT, DRHO, DM3, DBZ = 2.0, 0.5, 0.25, 0.125, 0.0625


def deck_path(deck):
    return os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        deck + ".athinput")


def leg_args(leg):
    """Command-line overrides of a leg (Cartesian and isothermal legs)."""
    p = LEGS[leg]
    args = [] if p["cyl"] else ["coord/system=cartesian"]
    if p.get("iso"):
        args += ["mhd/eos=isothermal", f"problem/dbr={p['dbr']}"]
    if p.get("tab3t"):
        args += ["mhd/eos=tabulated_3t", "mhd/nscalars=1",
                 f"mhd/eos_table={os.path.join(testutils._repo_root(), EOS_TABLE)}",
                 f"problem/dbr={p['dbr']}", f"problem/de={p['de']}"]
    return args


def _vol(p, a, b, lphi, lz):
    if p["cyl"]:
        return 0.5 * (b * b - a * a) * lphi * lz
    return (b - a) * lphi * lz


def expected(leg):
    """Closed-form L1 columns, RMS, L-infty and the two pdf rows of a leg."""
    p = LEGS[leg]
    r1, r2, r_s = p["r1"], p["r2"], p["r_s"]
    vtot = _vol(p, r1, r2, p["lphi"], p["lz"])
    v_in = _vol(p, r1, r_s, p["lphi"], p["lz"])
    v_out = _vol(p, r_s, r2, p["lphi"], p["lz"])
    dbr = p.get("dbr", 0.0)
    de = p.get("de", 0.0)
    if p["mhd"] and p.get("iso"):
        # isothermal: d M1 M2 M3 B1 B2 B3 (no energy column)
        l1 = [DRHO * v_in / vtot, 0.0, 0.0, DM3, dbr, 0.0, DBZ * v_in / vtot]
    elif p["mhd"]:
        # ideal or tabulated_3t (both nmhd = 5): d M1 M2 M3 E B1 B2 B3
        l1 = [DRHO * v_in / vtot, 0.0, 0.0, DM3, de, dbr, 0.0, DBZ * v_in / vtot]
    else:
        l1 = [DRHO * v_in / vtot, 0.0, 0.0, DM3, 0.0]
    # L-infty keeps its pre-#405 meaning: max |du| dx1*dx2*dx3 / (Lx1*Lx2*Lx3) = max|du|/N
    ncell = p["nx1"] * p["nx2"] * p["nx3"]
    linf = max(DRHO, DM3, DBZ if p["mhd"] else 0.0, dbr, de) / ncell
    rms = float(np.sqrt(np.sum(np.square(l1))))
    vol_pdf = np.array([0.0, v_out, 0.0, v_in, 0.0])
    mass_pdf = np.array([0.0, RHO_OUT * v_out, 0.0, RHO_IN * v_in, 0.0])
    return np.array(l1), rms, linf, vol_pdf, mass_pdf


def expected_header(leg):
    """Column names of the -errs.dat header: one name per written column (#445)."""
    p = LEGS[leg]
    names = ["d_L1", "M1_L1", "M2_L1", "M3_L1"]
    if not p.get("iso"):
        names.append("E_L1")
    if p["mhd"]:
        names += ["B1_L1", "B2_L1", "B3_L1"]
    return ["Nx1", "Nx2", "Nx3", "Ncycle", "RMS-L1", "L-infty"] + names


def read_header(path):
    with open(path) as fh:
        first = fh.readline()
    assert first.startswith("#"), f"{path}: no header line"
    return first[1:].split()


def clear(run_dir, deck):
    for f in [os.path.join(run_dir, deck + "-errs.dat")] + glob.glob(
            os.path.join(run_dir, "pdf_*", deck + ".*.pdf")):
        if os.path.exists(f):
            os.remove(f)


def read_pdf(run_dir, file_id, deck):
    """The t = 0 histogram row (nbin + 2 values) of pdf output ``file_id``."""
    path = os.path.join(run_dir, f"pdf_{file_id}", f"{deck}.00000.pdf")
    with open(path) as fh:
        rows = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    return np.array([float(x) for x in rows[0].split()])


def check(run_dir, leg):
    """Compare the -errs.dat row and the pdf rows written in ``run_dir`` with ``leg``."""
    deck = LEGS[leg]["deck"]
    l1, rms, linf, vol_pdf, mass_pdf = expected(leg)
    errs_path = os.path.join(run_dir, deck + "-errs.dat")
    assert read_header(errs_path) == expected_header(leg), (
        f"{leg}: -errs.dat header {read_header(errs_path)}, want {expected_header(leg)}")
    errs = np.loadtxt(errs_path, comments="#", ndmin=2)
    assert errs.shape[0] == 1, f"{leg}: expected one -errs.dat row, got {errs.shape[0]}"
    row = errs[0]
    got_l1 = row[6:]
    assert got_l1.shape == l1.shape, f"{leg}: {got_l1.shape} L1 columns, want {l1.shape}"
    np.testing.assert_allclose(got_l1, l1, rtol=RTOL_ERRS, atol=0.0,
                               err_msg=f"{leg}: L1 columns")
    np.testing.assert_allclose(row[4], rms, rtol=RTOL_ERRS, err_msg=f"{leg}: RMS-L1")
    np.testing.assert_allclose(row[5], linf, rtol=RTOL_ERRS, err_msg=f"{leg}: L-infty")
    np.testing.assert_allclose(read_pdf(run_dir, "vol", deck), vol_pdf, rtol=RTOL_PDF,
                               atol=0.0, err_msg=f"{leg}: volume-weighted pdf")
    np.testing.assert_allclose(read_pdf(run_dir, "mass", deck), mass_pdf, rtol=RTOL_PDF,
                               atol=0.0, err_msg=f"{leg}: mass-weighted pdf")


def _run_leg(leg):
    run_dir = os.path.join(testutils.unit_build_dir(NAME), "src")
    deck = LEGS[leg]["deck"]
    clear(run_dir, deck)
    ok = testutils.run_unit_test(NAME, input_file=deck_path(deck), args=leg_args(leg))
    assert ok, f"{leg}: run failed"
    check(run_dir, leg)


def test_hydro_cylindrical():
    """(r,phi,z) annular sector: L1 and pdf weights are the annular-sector volumes."""
    _run_leg("hydro_cyl")


def test_mhd_rz_amr():
    """Same (r,z) cylinder with AMR enabled (arrays sized for max_nmb_per_rank)."""
    _run_leg("mhd_rz_amr")


def test_mhd_rz():
    """(r,z) solid cylinder, MHD (incl. the B columns)."""
    _run_leg("mhd_rz")


def test_mhd_rz_isothermal():
    """Isothermal MHD: L-infty sees the B_r error (#423; it read IEN+n, past B1)."""
    _run_leg("mhd_rz_iso")


def test_mhd_rz_tabulated_3t():
    """tabulated_3t MHD: the E column is written, the B columns follow it (#445)."""
    _run_leg("mhd_rz_tab3t")


def test_hydro_cartesian():
    """Cartesian: dx1*dx2*dx3 weights, as before #405."""
    _run_leg("hydro_cart")
