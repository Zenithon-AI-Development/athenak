"""
Red-first component test for the B2 McBride soft quantitative anchor (issue [B2-S2]/#155,
PRD #138, ADR-0008).

A *component* test (not a physics-sim test): it exercises the exact reductions + oracle
dispatch the faithful B2 Stage-1 benchmark
(``cylindrical/test_verify_maglif_b2_ellison_cpu.py``) wires into for its SOFT
quantitative anchor, without running a simulation, so it stays in the fast CPU component
band.  It pins:

* the committed McBride ``growth_fraction`` scalar datum (band [0.05, 0.15]) and that the
  oracle PASSES an in-band growth fraction and FAILS an out-of-band one (the anchor is
  real, not vacuous);
* the pure reductions in ``mcbride_b2_anchor`` (spike/bubble extrema, growth fraction,
  convergence x, the McBride printed fit laws read from the committed ``fit_laws`` block);
* that a reported (non-binding) row + the overlay render without hard-failing -- the
  report-only contract (#155: never hard-fail; escalate a persistent miss as a note).

Oracle: Layer 1 -- literature.  The committed experimental datum (via
``GroundTruthOracle``); component test, no simulation.  Auto-collected by
run_test_suite.py (module name contains ``_cpu``).
"""

# Modules
import math
import os

import numpy as np
import pytest

import test_suite.verification.ground_truth_oracle as gto
import test_suite.verification.mcbride_b2_anchor as mb2
import test_suite.verification.scorecard as scorecard
import test_suite.verification.experiment_overlay as overlay

B2_BENCH = "B2"
GF_DATUM = "growth_fraction"
R0_UM = 3468.8  # committed initial outer-liner radius r_o 3.4688 mm in um


@pytest.fixture(autouse=True)
def _clean_scorecard():
    """Each test runs against an empty scorecard, then any suite rows are restored.

    The scorecard is a process-wide singleton shared with the benchmark tests; snapshot
    and restore so this component test never clobbers the real suite scorecard, whatever
    the collection order.
    """
    saved = scorecard.rows()
    scorecard.reset()
    yield
    scorecard.set_rows(saved)


def test_b2_growth_fraction_datum_band_cpu():
    """The committed McBride growth-fraction datum is non-pending with the [0.05,0.15]
    band (midpoint 0.10 +/- 0.05), carrying full provenance."""
    oracle = gto.GroundTruthOracle.from_committed()
    datum = oracle.get(B2_BENCH, GF_DATUM)
    assert datum.kind == "scalar"
    assert not datum.is_pending, "growth-fraction datum must be a stated value"
    assert datum.value == pytest.approx(0.10)
    assert datum.tolerance_band() == pytest.approx(0.05)
    # Provenance is enforced on load (ADR-0008): the datum carries its citation.
    assert datum.source.get("doi")


def test_b2_growth_fraction_oracle_discriminates_cpu():
    """The oracle PASSES an in-band growth fraction and FAILS an out-of-band one -- the
    soft anchor genuinely discriminates (red->green proof for the datum)."""
    oracle = gto.GroundTruthOracle.from_committed()
    # In band: 0.10 (centre) and the band edges 0.05 / 0.15 all pass.
    for gf in (0.05, 0.10, 0.15):
        assert oracle.compare(B2_BENCH, GF_DATUM, gf).passed, f"{gf} should be in band"
    # Out of band on either side: a flat (no-growth) surface and an over-grown one fail.
    for gf in (0.0, 0.30):
        assert not oracle.compare(B2_BENCH, GF_DATUM, gf).passed, f"{gf} should fail"


def test_b2_growth_fraction_reduction_cpu():
    """``growth_fraction`` / ``convergence_x`` / extrema reduce a known surface right."""
    # Surface r(z) with a spike at 2.0, a bubble at 1.0, initial outer radius 3.0.
    r_out = [2.0, 1.0, 1.5, float("nan"), 1.8]
    r_spike, r_bubble = mb2.outer_surface_extrema(r_out)
    assert r_spike == pytest.approx(2.0)
    assert r_bubble == pytest.approx(1.0)
    # (R_spike - R_bubble)/(R0 - R_bubble) = (2-1)/(3-1) = 0.5.
    assert mb2.growth_fraction(r_spike, r_bubble, 3.0) == pytest.approx(0.5)
    # x = 1 - R_bubble/R_outer(0) = 1 - 1/4 = 0.75.
    assert mb2.convergence_x(1.0, 4.0) == pytest.approx(0.75)
    # No convergence yet (R_bubble == R0) -> growth fraction undefined (nan, not div0).
    assert math.isnan(mb2.growth_fraction(3.0, 3.0, 3.0))
    # All-NaN surface -> (nan, nan).
    sp, bu = mb2.outer_surface_extrema([float("nan"), float("nan")])
    assert math.isnan(sp) and math.isnan(bu)


def test_b2_fit_laws_committed_cpu():
    """The McBride printed fit laws are committed in the B2 ``fit_laws`` block and
    evaluate as 450*x - 90 (amplitude, um) and 750*x (wavelength, um)."""
    oracle = gto.GroundTruthOracle.from_committed()
    laws = mb2.fit_laws(oracle.meta(B2_BENCH))
    assert laws["x_definition"] == "1 - R_bubble/R_outer(0)"
    assert laws["growth_fraction_band"] == [0.05, 0.15]
    amp = laws["amplitude_um"]
    wav = laws["wavelength_um"]
    # amplitude_um(0.4) = 450*0.4 - 90 = 90 um; it is negative below x = 0.2 (90/450).
    assert mb2.linear_law(0.4, amp["slope"], amp["intercept"]) == pytest.approx(90.0)
    assert mb2.linear_law(0.1, amp["slope"], amp["intercept"]) < 0.0
    # wavelength_um(0.4) = 750*0.4 = 300 um.
    assert mb2.linear_law(0.4, wav["slope"], wav["intercept"]) == pytest.approx(300.0)
    assert laws["source"].get("doi")


def test_b2_growth_fraction_reported_not_binding_cpu():
    """A growth-fraction verdict is recorded as a NON-binding (report-only) scorecard row,
    even when it fails -- the #155 report-only contract (never hard-fail)."""
    oracle = gto.GroundTruthOracle.from_committed()
    # An out-of-band sim value: recorded FAIL but binding=False (reported, not asserted).
    res = oracle.compare(B2_BENCH, GF_DATUM, 0.40)
    assert not res.passed
    row = scorecard.record_result(res, binding=False, note="needs investigation (#155)")
    assert row.binding is False
    assert row.verdict == scorecard.FAIL
    assert "155" in str(row)
    assert len(scorecard.rows()) == 1


def test_b2_gf_validity_window_committed_cpu():
    """The committed ``fit_laws`` block carries McBride's measured abscissa domain
    x in [0.4, 0.95] (Fig. 7a; the nonlinear regime the 0.05-0.15 fraction is stated
    for), and ``in_validity_window`` discriminates inside from outside (#229)."""
    oracle = gto.GroundTruthOracle.from_committed()
    laws = mb2.fit_laws(oracle.meta(B2_BENCH))
    assert laws["x_valid_range"] == [0.4, 0.95]
    # The reduced CPU gate's deepest convergence (x~0.214) is OUTSIDE the window.
    assert not mb2.in_validity_window(0.214, laws)
    # The window itself (closed interval) is inside.
    for x in (0.4, 0.6, 0.95):
        assert mb2.in_validity_window(x, laws), f"x={x} should be in window"
    # Beyond the measured domain / undefined convergence are outside.
    assert not mb2.in_validity_window(0.96, laws)
    assert not mb2.in_validity_window(float("nan"), laws)


def test_b2_law_implied_growth_fraction_cpu():
    """McBride's OWN committed fit laws imply a growth fraction (450x - 90)/(R0*x)
    that sits inside the [0.05, 0.15] band across the validity window but FAR BELOW
    it at the reduced gate's x~0.214 -- the band is simply not attainable there, so
    an out-of-window comparison is a category error, not a physics miss (#229)."""
    oracle = gto.GroundTruthOracle.from_committed()
    laws = mb2.fit_laws(oracle.meta(B2_BENCH))
    lo, hi = laws["growth_fraction_band"]
    # Across the measured window the law-implied fraction is in McBride's own band.
    for x in (0.4, 0.6, 0.8, 0.95):
        gf = mb2.law_implied_growth_fraction(x, laws, R0_UM)
        assert lo <= gf <= hi, f"law-implied gf({x})={gf} outside [{lo},{hi}]"
    # At the gate's deepest convergence the law-implied fraction is ~0.008 << 0.05.
    gf_gate = mb2.law_implied_growth_fraction(0.214, laws, R0_UM)
    assert gf_gate == pytest.approx(0.00849, abs=5.0e-4)
    assert gf_gate < lo
    # Below x = 0.2 the printed amplitude law is negative (unphysical domain).
    assert mb2.law_implied_growth_fraction(0.15, laws, R0_UM) < 0.0
    # x <= 0 (no convergence): undefined, nan.
    assert math.isnan(mb2.law_implied_growth_fraction(0.0, laws, R0_UM))


def test_b2_band_limited_extrema_cpu():
    """``outer_surface_extrema`` with ``k_max`` band-limits the interface trace to the
    radiograph's own resolution before taking extrema (mirror of the #212 B1 fix):
    grid-scale (Nyquist) noise the instrument could never see must not inflate the
    spike-bubble excursion, while the resolved mode survives untouched (#229)."""
    n = 128  # paper-resolution axial zone count (Nyquist mode 64 > instrument k 53)
    i = np.arange(n)
    mode = 0.05 * np.cos(2.0 * np.pi * 3.0 * i / n)     # resolved k=3, amp 0.05
    nyq = 0.2 * np.where(i % 2 == 0, 1.0, -1.0)         # pure-Nyquist grid noise
    trace = 3.0 + mode + nyq
    # Unfiltered extrema count the grid noise: excursion ~ 2*(0.05 + 0.2) = 0.5
    # (up to the discrete sampling of the k=3 cosine extrema).
    sp_raw, bu_raw = mb2.outer_surface_extrema(trace)
    assert sp_raw - bu_raw == pytest.approx(0.5, abs=2.0e-3)
    # Band-limited to k <= 53 the Nyquist mode vanishes exactly; k=3 survives.
    sp, bu = mb2.outer_surface_extrema(trace, k_max=53)
    assert sp - bu == pytest.approx(0.1, abs=2.0e-3)
    assert sp == pytest.approx(3.05, rel=1.0e-6)
    # NaN zones (failed interface finds) are interpolated, not fatal.
    trace_nan = 3.0 + mode
    trace_nan[10] = float("nan")
    sp2, bu2 = mb2.outer_surface_extrema(trace_nan, k_max=53)
    assert sp2 - bu2 == pytest.approx(0.1, rel=1.0e-2)
    # All-NaN stays (nan, nan) with k_max too.
    sp3, bu3 = mb2.outer_surface_extrema([float("nan")] * 4, k_max=53)
    assert math.isnan(sp3) and math.isnan(bu3)


def _synthetic_trajectory(x_final, gf_final, r0=3.4688, nsnap=5):
    """Times + spike/bubble arrays converging to (x_final, gf_final) at the end."""
    times = np.linspace(0.0, 20.0, nsnap)
    xs = np.linspace(0.0, x_final, nsnap)
    r_bubble = r0 * (1.0 - xs)
    r_spike = r_bubble + gf_final * (r0 - r_bubble)
    kdom = np.array([0.0] + [3.0] * (nsnap - 1))
    return times, r_spike, r_bubble, kdom


def test_b2_gf_report_out_of_window_records_pending_cpu():
    """The Stage-2 report at a convergence OUTSIDE McBride's validity window records
    the growth fraction as PENDING (out-of-regime; deeper run needed), NOT as a FAIL:
    comparing x~0.214 against a band stated for x in [0.4, 0.95] near stagnation is
    the #229 timing-convention category error."""
    import test_suite.cylindrical.test_verify_maglif_b2_ellison_cpu as b2

    # Replicate the recorded miss: gf = 0.3455 at x = 0.214 (scorecard.txt, #229).
    times, r_spike, r_bubble, kdom = _synthetic_trajectory(0.214, 0.3455)
    gf_final, x_final = b2._report_mcbride_anchor(times, r_spike, r_bubble, kdom)
    assert gf_final == pytest.approx(0.3455, rel=1.0e-6)
    assert x_final == pytest.approx(0.214, rel=1.0e-6)
    gf_rows = [r for r in scorecard.rows() if "growth fraction" in r.observable]
    assert len(gf_rows) == 1
    row = gf_rows[0]
    assert row.verdict == scorecard.PENDING, (
        "an out-of-window comparison must be reported PENDING, not "
        f"{row.verdict}: the McBride band is only stated for x in [0.4, 0.95]"
    )
    assert row.binding is False
    assert "0.4" in str(row.note)          # the note names the validity window
    assert row.sim == pytest.approx(0.3455, rel=1.0e-6)  # measured value still shown


def test_b2_gf_report_in_window_compares_cpu():
    """The Stage-2 report at a convergence INSIDE the validity window compares against
    the [0.05, 0.15] band as before (report-only): in-band -> PASS row."""
    import test_suite.cylindrical.test_verify_maglif_b2_ellison_cpu as b2

    times, r_spike, r_bubble, kdom = _synthetic_trajectory(0.6, 0.09)
    gf_final, x_final = b2._report_mcbride_anchor(times, r_spike, r_bubble, kdom)
    assert gf_final == pytest.approx(0.09, rel=1.0e-6)
    assert x_final == pytest.approx(0.6, rel=1.0e-6)
    gf_rows = [r for r in scorecard.rows() if "growth fraction" in r.observable]
    assert len(gf_rows) == 1
    assert gf_rows[0].verdict == scorecard.PASS
    assert gf_rows[0].binding is False     # Stage 2 stays report-only (soft anchor)


def test_b2_qc_provenance_committed_cpu():
    """The Stage-2 digitization-QC evidence (fit-law transcription checks) is COMMITTED
    under the digitization-review tree with a provenance README (#229 AC#2) -- the
    provenance trail for the 450x-90 / 750x laws is reproducible from the repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    qc_dir = os.path.join(here, "ground_truth", "digitization_review", "b2_qc")
    expected = [
        "README.md",
        "fig7a_fitlaw.png",
        "fig7b_fitlaw.png",
        "mcbride2012_fig6_7_column.png",
        "mcbride2012_fig6_radii_vs_time.png",
        "mcbride2012_fig7a_amplitude.png",
    ]
    for name in expected:
        path = os.path.join(qc_dir, name)
        assert os.path.isfile(path), f"missing committed B2 QC evidence: {path}"
        assert os.path.getsize(path) > 0
    with open(os.path.join(qc_dir, "README.md")) as fh:
        readme = fh.read()
    assert "10.1103/PhysRevLett.109.135004" in readme   # primary-source DOI
    assert "450" in readme and "750" in readme          # the QC'd fit laws


def test_b2_growth_fraction_overlay_writes_png_cpu(tmp_path):
    """The growth-fraction overlay (gf(t) time series + the McBride [0.05,0.15] band)
    renders to a PNG without error."""
    t = [0.0, 5.0, 10.0, 15.0, 20.0]
    gf = [0.0, 0.02, 0.06, 0.10, 0.13]
    out = overlay.overlay_scalars(
        "b2_growth_fraction_test", t, {"growth_fraction": gf},
        {"growth_fraction": {"exp_value": 0.10, "band": 0.05, "unit": "",
                             "sim_value": gf[-1]}},
        xlabel="t [ns]", title="B2 growth fraction (test)", outdir=str(tmp_path))
    assert os.path.isfile(out)
    assert os.path.getsize(out) > 0


# ---- #263: McBride-faithful BULK spike/bubble reduction ------------------------------
def _liner_field(r_out, nr=288, rmax=3.6, rho=1.0):
    """Uniform-density liner (rho in every cell the surface r_out(z) reaches into).

    The partial surface cell carries the full density: the reduction itself clips the
    spike region at the sub-cell r_out(z), so the geometry is exact by construction.
    """
    dr = rmax / nr
    r = (np.arange(nr) + 0.5) * dr
    dens = np.where((r - 0.5 * dr)[None, :] < np.asarray(r_out)[:, None], rho, 0.0)
    return r, dens


def _sine_com_oracle(R, a, r_b):
    """Independent oracle: cylindrical centre of mass of the material between r_b and
    the surface R + a sin(theta), by quadrature of the closed-form radial integrals
    int r^2 dr = (top^3 - r_b^3)/3 and int r dr = (top^2 - r_b^2)/2 over one period
    (2e6-point periodic rectangle rule, spectrally accurate away from the clip; the
    clip kink at r_b costs < 1e-12 here).  numpy only: CI installs no scipy."""
    t = np.linspace(0.0, 2.0 * math.pi, 2_000_000, endpoint=False)
    top = np.maximum(R + a * np.sin(t), r_b)
    return float(np.sum(top ** 3 - r_b ** 3) / 3.0 / (np.sum(top ** 2 - r_b ** 2) / 2.0))


def test_b2_bulk_single_mode_matches_analytic_cpu():
    """A single resolved sinusoid r_out = R + a sin(k z) on a uniform liner: the
    dominant-bubble edge is the trough (R - a, up to the half-zone axial sampling of
    the trough) and the spike radius is the analytic centre of mass of the material
    beyond it (dense-quadrature oracle, independent of the cell-sum implementation) --
    about 0.75 a above the bubble, NOT the 2 a crest-to-trough excursion of max/min."""
    R, a, nz, k = 3.0, 0.05, 128, 4
    z = (np.arange(nz) + 0.5) / nz
    r_out = R + a * np.sin(2.0 * np.pi * k * z)
    for nr in (144, 1152):
        r, rho = _liner_field(r_out, nr=nr)
        assert mb2.dominant_mode(r_out, k_max=53) == k
        sp, bu = mb2.bulk_spike_bubble(r, rho, r_out, k_max=53)
        # Troughs fall half a zone off the sampled z: cos(pi k / nz) sampling factor.
        assert bu == pytest.approx(R - a * math.cos(math.pi * k / nz), abs=1.0e-9)
        # Only the small midpoint error of int r^2 dr remains (no cell-width bias).
        assert sp == pytest.approx(_sine_com_oracle(R, a, bu), abs=3.0e-5)
        assert (sp - bu) / a == pytest.approx(0.75, abs=0.02)
    # The raw extrema the bulk measure replaces see the full crest-to-trough excursion.
    xs, xb = mb2.outer_surface_extrema(r_out, k_max=53)
    assert (xs - xb) / a == pytest.approx(2.0, abs=0.01)


def test_b2_bulk_flat_surface_gives_nan_growth_fraction_cpu():
    """A flat (1-D) surface: no spike structure, R_spike == R_bubble == r_out exactly
    (FFT round-off in the bubble edge is snapped), so the t=0 growth fraction with
    R0 = (R_spike + R_bubble)/2 is nan (0/0, 'no convergence yet'), never 1 or 2."""
    for nz in (48, 128):
        for v in (3.4688, 3.49995, 3.40001):
            r_out = np.full(nz, v)
            r, rho = _liner_field(r_out, nr=64)
            sp, bu = mb2.bulk_spike_bubble(r, rho, r_out, k_max=53)
            assert bu == pytest.approx(v, abs=1.0e-12)
            assert sp == bu
            assert math.isnan(mb2.growth_fraction(sp, bu, 0.5 * (sp + bu)))


def test_b2_bulk_ignores_off_tip_needles_cpu():
    """One-zone needles (a dip and a spike) AWAY from the bubble tips -- the pointwise
    extremes that inflate max/min -- leave the dominant-bubble edge almost unchanged
    and move the spike centre of mass only by their small mass share, while the extrema
    jump by the needle size.  (A needle sitting ON a tip and inside the instrument band
    is read as-is: a radiograph would resolve it.)"""
    R, a, nz, k = 3.0, 0.05, 128, 4
    z = (np.arange(nz) + 0.5) / nz
    clean = R + a * np.sin(2.0 * np.pi * k * z)
    needles = clean.copy()
    needles[3] = R - 0.3          # dip away from any trough (troughs near zones 23/55/..)
    needles[40] = R + 0.3         # spike away from any crest
    r, rho_c = _liner_field(clean, nr=576)
    _, rho_n = _liner_field(needles, nr=576)
    sp_c, bu_c = mb2.bulk_spike_bubble(r, rho_c, clean)
    sp_n, bu_n = mb2.bulk_spike_bubble(r, rho_n, needles)
    xs_c, xb_c = mb2.outer_surface_extrema(clean)
    xs_n, xb_n = mb2.outer_surface_extrema(needles)
    assert (xs_n - xb_n) - (xs_c - xb_c) > 0.4          # extrema eat both needles
    # The needles leak into the low-passed trough positions only at O(needle/nz).
    assert abs(bu_n - bu_c) < 0.15 * a
    # The spike CoM moves by the needle's mass share only (a 0.3 mm needle one zone
    # wide is ~5 % of the spike mass, sitting ~0.17 mm out): a ~20 % change, versus
    # the ~600 % change of the max/min excursion.
    d_bulk = abs((sp_n - bu_n) - (sp_c - bu_c)) / (sp_c - bu_c)
    d_ext = ((xs_n - xb_n) - (xs_c - xb_c)) / (xs_c - xb_c)
    assert d_bulk < 0.25
    assert d_bulk < 0.05 * d_ext


def test_b2_bulk_converges_under_grid_noise_cpu():
    """Grid-seeded structure (independent per-zone surface noise of FIXED amplitude, so
    a finer grid carries MORE independent noise modes) inflates the band-limited max/min
    excursion (the #229 extreme-value pathology; the band limit only caps it) while the
    bulk amplitude's error SHRINKS with refinement (only the noise inside the dominant
    bubble shape, k <= 3 k_dom, reaches the edge, and the spike CoM averages every
    zone).  Oracle: the analytic noiseless single-mode values (bubble R - a cos(pi
    k/nz), spike from the quadrature centre of mass), not the implementation.  Averaged
    over seeds so the trend is not a single draw."""
    R, a, k, sig = 3.0, 0.05, 4, 0.01
    rng = np.random.default_rng(263)
    excess_bulk, excess_ext = [], []
    for nz in (48, 128, 512):
        z = (np.arange(nz) + 0.5) / nz
        clean = R + a * np.sin(2.0 * np.pi * k * z)
        bu_ref = R - a * math.cos(math.pi * k / nz)
        amp_ref = _sine_com_oracle(R, a, bu_ref) - bu_ref
        eb, ee = [], []
        for _ in range(12):
            noisy = clean + sig * rng.standard_normal(nz)
            r, rho_n = _liner_field(noisy, nr=576)
            sp_n, bu_n = mb2.bulk_spike_bubble(r, rho_n, noisy, k_max=53)
            eb.append(abs((sp_n - bu_n) - amp_ref) / amp_ref)
            xs_n, xb_n = mb2.outer_surface_extrema(noisy, k_max=53)
            ee.append(((xs_n - xb_n) - 2.0 * a) / (2.0 * a))
        excess_bulk.append(float(np.mean(eb)))
        excess_ext.append(float(np.mean(ee)))
    # Band-limited extrema: inflated by the extreme-value statistic at every resolution
    # (the band limit stops the divergence above Nyquist 53, not the inflation).
    assert min(excess_ext) > 0.15, excess_ext
    # Bulk: small, and decreasing under refinement (sig / a = 20 % per zone).
    assert max(excess_bulk) < 0.1, excess_bulk
    assert excess_bulk[-1] < excess_bulk[0], excess_bulk
    assert excess_bulk[-1] < 0.25 * excess_ext[-1], (excess_bulk, excess_ext)
    print(f"[#263] grid-noise excess bulk {excess_bulk} vs band-limited extrema "
          f"{excess_ext} (nz 48/128/512)")


def test_b2_bulk_bubble_edge_continuous_across_mode_ties_cpu():
    """On a broadband multimode surface (the gate's participation is 8-11) a 1 %
    amplitude jitter -- enough to swap which of two near-tied modes is the argmax --
    moves the dominant-bubble edge by a small fraction of the surface rms: the mode
    weighting is continuous, it does not jump with the argmax (review of #263)."""
    rng = np.random.default_rng(2)
    nz = 96
    z = np.arange(nz) / nz
    shifts = []
    for _ in range(100):
        amps = 1.0 + 0.05 * rng.standard_normal(19)
        ph = rng.uniform(0.0, 2.0 * np.pi, 19)
        amps2 = amps * (1.0 + 0.01 * rng.standard_normal(19))
        tr = [3.0 + sum(0.01 * aa[i] * np.cos(2.0 * np.pi * (i + 2) * z + ph[i])
                        for i in range(19)) for aa in (amps, amps2)]
        b1_, b2_ = (mb2.dominant_bubble_radius(t, k_max=53) for t in tr)
        shifts.append(abs(b1_ - b2_) / np.std(tr[0]))
    assert max(shifts) < 0.1, max(shifts)


def test_b2_dominant_mode_ignores_nyquist_zigzag_cpu():
    """The Nyquist bin (an odd-even zone zigzag) is excluded from the mode spectrum:
    a zigzag of about half the seeded amplitude must not be called the dominant mode
    (its rfft magnitude is not doubled like the other bins)."""
    nz = 48
    i = np.arange(nz)
    z = i / nz
    tr = 3.0 + 0.05 * np.sin(2.0 * np.pi * 4 * z) + 0.03 * np.where(i % 2 == 0, 1.0, -1.0)
    assert mb2.dominant_mode(tr, k_max=53) == 4
    ks, amps = mb2.mode_spectrum(tr, k_max=53)
    assert ks.max() == nz // 2 - 1
    assert amps[list(ks).index(4)] == pytest.approx(0.05, rel=1.0e-9)


def test_b2_bulk_nan_handling_cpu():
    """NaN interface zones are interpolated for the bubble edge and contribute no spike
    material; an all-NaN trace gives (nan, nan)."""
    R, a, nz = 3.0, 0.05, 64
    z = (np.arange(nz) + 0.5) / nz
    r_out = R + a * np.sin(2.0 * np.pi * 2 * z)
    r, rho = _liner_field(r_out, nr=576)
    holed = r_out.copy()
    holed[5] = float("nan")
    sp, bu = mb2.bulk_spike_bubble(r, rho, holed)
    sp0, bu0 = mb2.bulk_spike_bubble(r, rho, r_out)
    assert bu == pytest.approx(bu0, abs=2.0e-3)
    assert sp == pytest.approx(sp0, abs=2.0e-3)
    sp_n, bu_n = mb2.bulk_spike_bubble(r, rho, np.full(nz, np.nan))
    assert math.isnan(sp_n) and math.isnan(bu_n)


def _analytic_bubble_oracle(f, k):
    """Independent oracle: mean over the k bubbles of the local minimum of the analytic
    surface f(z), z in [0, 1), each found by dense sampling (2e5 points) inside one
    wavelength window centred on the k-mode trough, refined by a parabola through the
    best sample and its neighbours (numpy only, not the reduction; CI has no scipy)."""
    lam = 1.0 / k
    mins = []
    for j in range(k):
        zc = (j + 0.75) * lam                      # trough of sin(2 pi k z)
        zz = np.linspace(zc - 0.5 * lam, zc + 0.5 * lam, 200_001)
        fz = f(zz)
        i = int(np.clip(np.argmin(fz), 1, zz.size - 2))
        f0, f1, f2 = fz[i - 1], fz[i], fz[i + 1]
        den = f0 - 2.0 * f1 + f2
        mins.append(f1 - 0.125 * (f2 - f0) ** 2 / den if den > 0.0 else f1)
    return float(np.mean(mins))


@pytest.mark.parametrize("k1_amp, k_mrt, k2, a2", [
    (0.0, 4, 12, 0.02),     # in-band secondary mode crest beside the bubble (review #1)
    (0.0, 4, 12, 0.035),
    (0.06, 8, 0, 0.0),      # box-scale k=1 hump larger than the MRT mode (review #2)
])
def test_b2_bubble_edge_follows_real_bubbles_cpu(k1_amp, k_mrt, k2, a2):
    """The dominant-bubble edge is the depth of the REAL bubbles of the dominant train,
    also when an in-band secondary mode moves/deepens them or a box-scale k=1 mode is
    larger than the MRT mode.  Oracle: the analytic surface's local minima (dense
    numpy search)."""
    nz, a = 512, 0.05

    def f(z):
        return (3.0 + a * np.sin(2.0 * np.pi * k_mrt * z)
                + a2 * np.sin(2.0 * np.pi * k2 * z) + k1_amp * np.sin(2.0 * np.pi * z))

    z = np.arange(nz) / nz
    bu = mb2.dominant_bubble_radius(f(z), k_max=53)
    assert bu == pytest.approx(_analytic_bubble_oracle(f, k_mrt), abs=0.05 * a)


def test_b2_bubble_edge_ignores_grid_zigzag_cpu():
    """An odd-even zone zigzag (the grid Nyquist mode, inside the instrument band at the
    CPU gate) shifts every bubble tip coherently when nz/k is even; it must not move
    the dominant-bubble edge (review #3).  Oracle: the zigzag-free analytic trough."""
    nz, a, k = 48, 0.05, 4
    i = np.arange(nz)
    clean = 3.0 + a * np.sin(2.0 * np.pi * k * (i + 0.5) / nz)
    ref = 3.0 - a * math.cos(math.pi * k / nz)
    for sgn in (1.0, -1.0):
        zz = clean + sgn * 0.01 * np.where(i % 2 == 0, 1.0, -1.0)
        assert mb2.dominant_bubble_radius(zz, k_max=53) == pytest.approx(ref, abs=1.0e-9)


# ---------------------------------------------------------------------------------------
# #353: the three-grid Richardson / GCI helper used for the B2 grid study (the study
# itself is a recorded decision in docs/verification.md, not a test), checked on
# manufactured sequences (analytic oracle) and on its edge cases.
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("p_true", [1.0, 2.0])
def test_gci_manufactured_sequence_cpu(p_true):
    """f(h) = f0 + C h^p on h = 4, 2, 1: the helper returns p, f0 and the Celik GCI."""
    f0, c = 0.08, -0.004
    fc, fm, ff = (f0 + c * h ** p_true for h in (4.0, 2.0, 1.0))
    g = mb2.grid_convergence_index(fc, fm, ff, r=2.0)
    assert g["kind"] == "monotone"
    assert g["p"] == pytest.approx(p_true, rel=1e-12)
    assert g["f_ext"] == pytest.approx(f0, rel=1e-12)
    # Celik et al. 2008 Eq. 6: GCI = 1.25 |(f2 - f1)/f1| / (r^p - 1)
    assert g["gci"] == pytest.approx(1.25 * abs((fm - ff) / ff) / (2.0 ** p_true - 1.0))


def test_gci_classifies_oscillatory_and_divergent_cpu():
    """R = e21/e32 < 0 is oscillatory, R >= 1 divergent; neither yields an order."""
    osc = mb2.grid_convergence_index(0.10, 0.12, 0.11)
    assert osc["kind"] == "oscillatory" and math.isnan(osc["p"])
    div = mb2.grid_convergence_index(0.27, 0.31, 0.40)   # growing increments
    assert div["kind"] == "divergent" and math.isnan(div["f_ext"])


def test_gci_edge_cases_cpu():
    """Equal solutions are indeterminate; bad input raises instead of classifying."""
    for triple in ((0.1, 0.1, 0.1), (0.2, 0.1, 0.1), (0.1, 0.1, 0.2)):
        g = mb2.grid_convergence_index(*triple)
        assert g["kind"] == "indeterminate" and math.isnan(g["gci"])
    with pytest.raises(ValueError):
        mb2.grid_convergence_index(0.1, float("nan"), 0.2)
    with pytest.raises(ValueError):
        mb2.grid_convergence_index(0.1, 0.2, 0.25, r=1.0)
    assert math.isnan(mb2.grid_convergence_index(0.3, 0.1, 0.0)["gci"])  # f_fine = 0
