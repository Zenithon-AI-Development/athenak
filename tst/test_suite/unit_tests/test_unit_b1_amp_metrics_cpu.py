"""Sinars-observable amplitude reductions for the B1 harness (#120).

The b1_window120_204 acceptance run (refined 432x4x192, radiation-ON, local
opacity) exposed a metric mismatch: the mode-4 FOURIER amplitude of the outer
interface saturates near lambda/2pi and phase-rotates once the seeded MRT goes
nonlinear (1.3x "growth", then decay), while the physical spike-bubble
amplitude keeps growing (0.021 -> 0.094 mm, 4.5x, by 84 ns).  Sinars 2011
measures SPIKE-TO-BUBBLE amplitude on radiograph limbs, so the committed
B1 curve must be compared against that observable:

  _spike_bubble_amp(rz)   = (max - min)/2 of an interface trace (B2 convention:
                            spike = max radius, bubble = min, run-in MRT)
  _limb_edge(x, sigma)    = per-z outermost half-max crossing of the synthetic
                            radiograph Sigma(z, x) (the bright-limb edge; superseded
                            for a_sb by the 50 % transmission edge, #223 -- see the
                            last tests in this file)

The post-#211 three-resolution acceptance then exposed the MIRROR failure (#212):
the unfiltered (max - min) admits every wavelength the grid supports, MRT growth
goes like sqrt(k), and so a_sb roughly DOUBLED per refinement (0.0162 / 0.0403 /
0.0798 mm at 60 ns for 288 / 432 / 864) -- grid-seeded modes, not the seeded one.
The Fourier projection was too narrow, the raw extremum too wide; the observable
needs a band:

  _band_limit(rz, k_max)  = real-FFT truncation of an axial trace to k <= k_max
                            (NaN rows interpolated first so the transform is
                            well-posed)
  _spike_bubble_amp(rz, k_max=...) = the same excursion measured on that band

Pure-python metric tests: no build, no run.

Oracle: Layer 1 -- analytic. Each reduction is checked on synthetic traces with a known
answer (a pure cosine of known amplitude, a known spike/bubble shape, a modulated shell
of known outer radius, added grid-scale noise); no simulation output is involved.
"""

import math

import numpy as np
import pytest

import test_suite.cylindrical.test_verify_maglif_b1_sinars_gpu as b1


def test_spike_bubble_equals_fourier_for_pure_cosine():
    """Linear regime: a clean single mode gives p2v == Fourier amp == seed."""
    zn = np.linspace(0.0, 1.0, 256, endpoint=False)
    seed = 0.02
    rz = 3.0 + seed * np.cos(2.0 * np.pi * 4 * zn)
    assert abs(b1._spike_bubble_amp(rz) - seed) < 1.0e-3 * seed
    assert abs(b1._mode_amp(rz, zn, 4) - seed) < 1.0e-2 * seed


def test_spike_bubble_sees_nonlinear_spikes_the_fundamental_misses():
    """Nonlinear regime: narrow spikes riding the mode carry the amplitude the
    fundamental cannot represent -- the exact failure seen in b1_window120_204."""
    zn = np.linspace(0.0, 1.0, 512, endpoint=False)
    rz = 3.0 + 0.01 * np.cos(2.0 * np.pi * 4 * zn)
    for zc in (0.0, 0.25, 0.5, 0.75):                      # spikes at the mode crests
        dz = np.minimum(np.abs(zn - zc), 1.0 - np.abs(zn - zc))
        rz += 0.08 * np.exp(-0.5 * (dz / 0.008) ** 2)
    a_true = 0.5 * (rz.max() - rz.min())
    a_sb = b1._spike_bubble_amp(rz)
    a_f = b1._mode_amp(rz, zn, 4)
    assert abs(a_sb - a_true) < 1.0e-12
    assert a_sb > 2.0 * a_f, (
        f"spike-bubble {a_sb:.4f} should dwarf the saturated fundamental {a_f:.4f}"
    )


def test_limb_edge_tracks_modulated_shell_outer_radius():
    """The radiograph limb edge follows the seeded outer-radius modulation."""
    nr, nz = 400, 64
    r = (np.arange(nr) + 0.5) * 0.01                       # dr = 10 um over [0, 4] mm
    zn = np.linspace(0.0, 1.0, nz, endpoint=False)
    delta = 0.06
    r_out = 3.0 + delta * np.cos(2.0 * np.pi * 4 * zn)
    dens = np.zeros((nz, 1, nr))
    for kz in range(nz):
        dens[kz, 0, (r >= 2.2) & (r <= r_out[kz])] = 1.0
    d = {"x1v": r, "dens": dens}
    x, sigma = b1._synthetic_radiograph(d)
    le = b1._limb_edge(x, sigma)
    assert np.all(np.isfinite(le))
    a_sb = b1._spike_bubble_amp(le)
    assert abs(a_sb - delta) < delta / 3.0, (
        f"limb-edge spike-bubble amp {a_sb:.4f} does not track the seeded {delta}"
    )


def test_spike_bubble_amp_nan_robust():
    """Rows where the interface finder failed (NaN) must not poison the metric."""
    rz = np.array([3.0, 3.1, np.nan, 2.9, np.nan, 3.05])
    a = b1._spike_bubble_amp(rz)
    assert np.isfinite(a)
    assert abs(a - 0.1) < 1.0e-12


# --- #212: band-limiting the observable -------------------------------------
#
# The cut is an INSTRUMENT RESPONSE, not a tuned harmonic count: a real radiograph
# cannot resolve structure below its own spatial resolution, so neither may the
# synthetic one we compare against it.  b1.K_MAX_BAND is that cutoff expressed in
# cycles across the axial domain; PERT_MODE = 4 is the seeded fundamental, so the
# band spans the fundamental plus its resolvable harmonics.


def _spiky_profile(zn, seed=0.01, spike=0.08, width=0.008):
    """Nonlinear single-mode profile: mode-4 carrier + narrow spikes on its crests."""
    rz = 3.0 + seed * np.cos(2.0 * np.pi * 4 * zn)
    for zc in (0.0, 0.25, 0.5, 0.75):
        dz = np.minimum(np.abs(zn - zc), 1.0 - np.abs(zn - zc))
        rz = rz + spike * np.exp(-0.5 * (dz / width) ** 2)
    return rz


def test_band_cutoff_sits_between_the_seeded_harmonics_and_the_grid():
    """The cutoff must admit the seeded mode's nonlinear harmonics and nothing the
    instrument could not have resolved."""
    assert b1.K_MAX_BAND > 4 * b1.PERT_MODE, (
        "band must keep at least the first few harmonics of the seeded mode"
    )
    # the 864 leg carries nx3 = 384 axial cells -> Nyquist 192 cycles/domain
    assert b1.K_MAX_BAND < 192, "band must cut BELOW the finest grid's Nyquist"


def test_band_limit_preserves_a_pure_fundamental():
    """Linear regime must be untouched: band-limiting a clean mode-4 cosine is a
    no-op, so the banded amplitude still recovers the seed exactly."""
    zn = np.linspace(0.0, 1.0, 256, endpoint=False)
    seed = 0.02
    rz = 3.0 + seed * np.cos(2.0 * np.pi * 4 * zn)
    banded = b1._band_limit(rz, b1.K_MAX_BAND)
    assert np.max(np.abs(banded - rz)) < 1.0e-9 * seed
    assert abs(b1._spike_bubble_amp(rz, k_max=b1.K_MAX_BAND) - seed) < 1.0e-3 * seed


def test_banded_amp_still_beats_the_saturated_fundamental():
    """The #208 property must survive: nonlinear spike structure built from
    harmonics of the seeded mode is physical and must still be counted."""
    zn = np.linspace(0.0, 1.0, 512, endpoint=False)
    rz = _spiky_profile(zn)
    a_band = b1._spike_bubble_amp(rz, k_max=b1.K_MAX_BAND)
    a_f = b1._mode_amp(rz, zn, 4)
    assert a_band > 1.5 * a_f, (
        f"banded spike-bubble {a_band:.4f} must still exceed the saturated "
        f"fundamental {a_f:.4f}"
    )


def test_banded_amp_rejects_grid_scale_noise():
    """Grid-seeded short-wavelength MRT must not enter the observable.

    Adding a near-Nyquist ripple inflates the raw extremum but must leave the
    banded amplitude essentially unchanged.
    """
    zn = np.linspace(0.0, 1.0, 512, endpoint=False)
    clean = _spiky_profile(zn)
    noisy = clean + 0.03 * np.cos(2.0 * np.pi * 200 * zn)     # k = 50 k_0, past the cut
    raw_clean = b1._spike_bubble_amp(clean)
    raw_noisy = b1._spike_bubble_amp(noisy)
    assert raw_noisy > 1.4 * raw_clean, (
        "test premise: the ripple must visibly inflate the UNFILTERED metric "
        f"({raw_noisy:.4f} vs {raw_clean:.4f})"
    )
    band_clean = b1._spike_bubble_amp(clean, k_max=b1.K_MAX_BAND)
    band_noisy = b1._spike_bubble_amp(noisy, k_max=b1.K_MAX_BAND)
    assert abs(band_noisy - band_clean) < 0.05 * band_clean, (
        f"banded metric moved {band_clean:.4f} -> {band_noisy:.4f} under pure "
        "grid-scale noise"
    )


def test_banded_amp_is_resolution_insensitive():
    """The #212 acceptance property in miniature.

    The same analytic interface, sampled at nz and 2 nz with grid-scale structure
    riding on it whose amplitude grows with the wavenumber the grid supports, must
    give the same banded amplitude -- while the unfiltered metric diverges, as
    432 -> 864 did (a_sb 0.0403 -> 0.0798 mm at 60 ns).
    """
    def sample(nz):
        zn = np.linspace(0.0, 1.0, nz, endpoint=False)
        k_grid = nz // 4                        # shortest mode the grid resolves well
        amp = 0.02 * (k_grid / 128.0)           # faster-growing the finer the grid
        return _spiky_profile(zn) + amp * np.cos(2.0 * np.pi * k_grid * zn)

    lo, hi = sample(512), sample(1024)
    raw_lo, raw_hi = b1._spike_bubble_amp(lo), b1._spike_bubble_amp(hi)
    assert raw_hi > 1.15 * raw_lo, (
        f"test premise: unfiltered metric must diverge ({raw_lo:.4f} -> {raw_hi:.4f})"
    )
    band_lo = b1._spike_bubble_amp(lo, k_max=b1.K_MAX_BAND)
    band_hi = b1._spike_bubble_amp(hi, k_max=b1.K_MAX_BAND)
    assert abs(band_hi - band_lo) < 0.05 * band_lo, (
        f"banded metric is resolution-dependent: {band_lo:.4f} -> {band_hi:.4f}"
    )


def test_band_limit_is_nan_robust():
    """NaN rows (failed interface finds) must be filled, not propagated."""
    zn = np.linspace(0.0, 1.0, 256, endpoint=False)
    rz = 3.0 + 0.02 * np.cos(2.0 * np.pi * 4 * zn)
    holed = rz.copy()
    holed[[7, 8, 100, 201]] = np.nan
    banded = b1._band_limit(holed, b1.K_MAX_BAND)
    assert np.all(np.isfinite(banded))
    a = b1._spike_bubble_amp(holed, k_max=b1.K_MAX_BAND)
    assert abs(a - 0.02) < 5.0e-2 * 0.02


def _core_skin_shell(skin_rho, delta=0.02, nz=64, nr=480, dr=0.0075):
    """Synthetic decompressing shell (#223): a dense core (rho 1, r 2.90-3.08 mm) plus a
    lower-density outer skin out to the seeded MRT surface r_out(z) = 3.20 + delta
    cos(2 pi 4 z/Lz).  As the skin densifies (skin_rho rising, the 45-55 ns breakout
    picture on the B1 coupled stack) the physical outer surface does NOT change."""
    r = (np.arange(nr) + 0.5) * dr
    zn = np.arange(nz) / nz
    r_out = 3.20 + delta * np.cos(2.0 * np.pi * 4 * zn)
    dens = np.zeros((nz, 1, nr))
    for kz in range(nz):
        dens[kz, 0, (r >= 2.90) & (r <= 3.08)] = 1.0
        dens[kz, 0, (r > 3.08) & (r <= r_out[kz])] = skin_rho
    return {"x1v": r, "dens": dens}


def test_a_sb_limb_does_not_switch_features_on_decompressing_shell():
    """#223 regression: the a_sb limb tracks the SAME feature (the seeded outer surface)
    while a decompressed skin densifies under a fixed surface.

    Oracle: the synthetic field's own outer surface amplitude delta = 0.02 mm (exact by
    construction; the cell-centred step field resolves it to within one radial cell of
    7.5 um).  The superseded relative half-max finder reproduces the B1 artifact on this
    field: once the skin's projection crosses half the core's peak, the per-z crossing
    hops from the core edge to the skin edge -- a > 2x single-step jump in a_sb (2.1x at
    51 -> 54 ns on the 432 leg) with the surface unchanged."""
    delta = 0.02
    skins = np.linspace(0.30, 0.95, 14)
    a_new, a_old = [], []
    for s in skins:
        x, sigma = b1._synthetic_radiograph(_core_skin_shell(s, delta))
        rz = b1._rho_rz(_core_skin_shell(s, delta))
        a_new.append(b1._spike_bubble_amp(b1._a_sb_edge(x, sigma, rz),
                                          k_max=b1.K_MAX_BAND))
        a_old.append(b1._spike_bubble_amp(b1._limb_edge(x, sigma), k_max=b1.K_MAX_BAND))
    a_new, a_old = np.array(a_new), np.array(a_old)
    # The a_sb limb measures the seeded surface at every skin density...
    assert np.all(np.abs(a_new - delta) < 0.0075), a_new
    # ...with no single-step jump between neighbouring skin densities.
    assert np.max(a_new[1:] / a_new[:-1]) < 1.05, a_new
    # The relative half-max finder (pre-#223) switches features on the same field.
    assert np.max(a_old[1:] / a_old[:-1]) > 2.0, a_old


def test_transmission_edge_level_is_absolute():
    """The 50 % transmission edge sits where the column density is ln2/mu (#223).

    Oracle: closed form with a HARD-CODED attenuation (NIST XCOM aluminium, 115.3 and
    50.33 cm^2/g at 6 and 8 keV, log-log interpolated to 6.151 keV by hand = 107.33
    cm^2/g; not read from the module).  A LOW-density annulus (code rho 0.01 =
    0.027 g/cc, r 2.9-3.2 mm) puts the edge ~230 um inside r_o, so the level, the
    g/cm^2 conversion (2.7 g/cc, 0.1 cm per mm) and the full-chord factor 2 all move it
    measurably: for x >= r_in the column is rho * 2 sqrt(r_o^2 - x^2)."""
    mu = 107.33
    assert b1.MU_AL == pytest.approx(mu, rel=1.0e-4)
    nr, nz, dr = 4000, 2, 0.001                        # 1 um cells over [0, 4] mm
    r = (np.arange(nr) + 0.5) * dr
    r_in, r_o, rho_code = 2.9, 3.2, 0.01
    dens = np.zeros((nz, 1, nr))
    dens[:, 0, (r >= r_in) & (r <= r_o)] = rho_code
    x, sigma = b1._synthetic_radiograph({"x1v": r, "dens": dens})
    edge = b1._transmission_edge(x, sigma)
    level = math.log(2.0) / mu                          # g/cm^2
    half_chord_cm = level / (2.0 * rho_code * 2.7)      # sqrt(r_o^2 - x^2) in cm
    x_e = math.sqrt(r_o ** 2 - (10.0 * half_chord_cm) ** 2)
    assert r_o - x_e > 0.05                            # the test has leverage
    assert np.all(np.abs(edge - x_e) < 3.0 * dr), (edge, x_e)
    # The relative half-max limb is a different level (here ~160 um further out).
    assert np.all(np.abs(b1._limb_edge(x, sigma) - edge) > 0.05)


def test_transmission_edge_nan_when_transparent_or_vacuum_opaque():
    """No limb where the column never reaches ln2/mu (transparent slice), and none
    when a mass-filled vacuum makes the column opaque out to the outer boundary
    (the edge would pin to x1max -- #291 regime); a_sb of an all-NaN trace is NaN,
    not a crash (#223 review)."""
    nr, nz, dr = 288, 3, 0.0125
    r = (np.arange(nr) + 0.5) * dr                     # the deck's 3.6 mm box
    dens = np.zeros((nz, 1, nr))
    dens[0, 0, (r >= 2.9) & (r <= 3.2)] = 1.0          # solid liner -> finite edge
    dens[1, 0, (r >= 2.9) & (r <= 3.2)] = 1.0e-4       # transparent -> NaN
    dens[2, 0, :] = 0.05                               # 0.135 g/cc everywhere -> NaN
    x, sigma = b1._synthetic_radiograph({"x1v": r, "dens": dens})
    edge = b1._transmission_edge(x, sigma)
    assert 3.15 < edge[0] <= 3.2 + dr                  # cell-centre x grid
    assert np.isnan(edge[1]) and np.isnan(edge[2])
    assert math.isnan(b1._spike_bubble_amp(np.full(4, np.nan), k_max=b1.K_MAX_BAND))


@pytest.mark.parametrize("r0,fill_gcc", [(3.0, 0.025), (1.4, 0.012), (1.4, 0.045)])
def test_transmission_edge_nan_when_thin_vacuum_sets_the_level(r0, fill_gcc):
    """A vacuum filled to ~0.01-0.05 g/cc (#291 regime) reaches ln2/mu on its long
    chords INSIDE the vacuum, outboard of the liner: the edge is then a flat line in the
    vacuum (a_sb -> 0) yet more than EDGE_GUARD_CELLS from x1max (#223 re-review).
    With the density at the edge cell checked (RHO_LIMB_MIN_GCC = 0.05 g/cc) these
    slices are NaN; a fill at or above the floor is indistinguishable from plasma.

    Oracle: closed form.  For a uniform fill f the vacuum-only column at impact x is
    2 f sqrt(R_box^2 - x^2); the test asserts (independently of the module) that this
    exceeds ln2/mu (hard-coded 107.33 cm^2/g) just outside the liner, so the unguarded
    edge must lie in the vacuum, and that the edge cell's density there is the fill."""
    mu, nr, nz, dr = 107.33, 288, 64, 0.0125          # the deck's 3.6 mm box
    r = (np.arange(nr) + 0.5) * dr
    zn = np.arange(nz) / nz
    r_out = r0 + 0.1 * np.cos(2.0 * np.pi * 4 * zn)   # true a = 0.1 mm
    dens = np.full((nz, 1, nr), fill_gcc / 2.7)
    for kz in range(nz):
        dens[kz, 0, (r >= r0 - 0.3) & (r <= r_out[kz])] = 1.0
    x_out = r0 + 0.1 + 2.0 * dr
    vac_col = 2.0 * fill_gcc * math.sqrt(3.6 ** 2 - x_out ** 2) * 0.1
    assert vac_col > math.log(2.0) / mu                # premise: vacuum alone is opaque
    x, sigma = b1._synthetic_radiograph({"x1v": r, "dens": dens})
    unguarded = b1._transmission_edge(x, sigma)
    assert np.all(unguarded > x_out)                   # edge sits in the vacuum
    assert b1._spike_bubble_amp(unguarded, k_max=b1.K_MAX_BAND) < 0.01
    edge = b1._a_sb_edge(x, sigma, b1._rho_rz({"x1v": r, "dens": dens}))
    assert np.all(np.isnan(edge)), edge


def test_transmission_edge_guard_keeps_real_liner_under_floor_vacuum():
    """The edge-cell density guard must not drop a real limb: a modulated solid liner
    in the deck's floor vacuum (~3e-4 g/cc) keeps a finite edge on every slice and
    a_sb equals the seeded amplitude (oracle: the field's own surface, a = 0.1 mm,
    to one radial cell)."""
    nr, nz, dr = 288, 64, 0.0125
    r = (np.arange(nr) + 0.5) * dr
    zn = np.arange(nz) / nz
    r_out = 3.0 + 0.1 * np.cos(2.0 * np.pi * 4 * zn)
    dens = np.full((nz, 1, nr), 3.0e-4 / 2.7)
    for kz in range(nz):
        dens[kz, 0, (r >= 2.7) & (r <= r_out[kz])] = 1.0
    x, sigma = b1._synthetic_radiograph({"x1v": r, "dens": dens})
    edge = b1._a_sb_edge(x, sigma, b1._rho_rz({"x1v": r, "dens": dens}))
    assert np.all(np.isfinite(edge))
    assert abs(b1._spike_bubble_amp(edge, k_max=b1.K_MAX_BAND) - 0.1) < dr


def test_transmission_edge_guard_keeps_smeared_liner_edge():
    """Upper bound on the guard floor (#223 re-review): a liner whose outer 0.3 mm falls
    off as a cubic ramp puts ~0.09-0.12 g/cc in the edge cell, the range of the clean
    B1 phase on the A100 run (0.10-0.19 g/cc).  The limb must stay finite on every slice
    and a_sb must equal the seeded surface amplitude (oracle: the field's own a = 0.1
    mm, to one radial cell); a floor raised to ~0.1 g/cc would drop these slices.  The
    edge-cell density is checked independently (hard-coded mu = 107.33 cm^2/g)."""
    mu, nr, nz, dr, w = 107.33, 288, 64, 0.0125, 0.3
    r = (np.arange(nr) + 0.5) * dr
    zn = np.arange(nz) / nz
    r_out = 3.0 + 0.1 * np.cos(2.0 * np.pi * 4 * zn)
    dens = np.full((nz, 1, nr), 1.0e-4)
    for kz in range(nz):
        dens[kz, 0, (r >= 2.7) & (r <= r_out[kz] - w)] = 1.0
        ramp = (r > r_out[kz] - w) & (r <= r_out[kz])
        dens[kz, 0, ramp] = ((r_out[kz] - r[ramp]) / w) ** 3
    x, sigma = b1._synthetic_radiograph({"x1v": r, "dens": dens})
    col = sigma * 2.7 * 0.1                             # g/cm^2
    lvl = math.log(2.0) / mu
    rho_edge = [dens[k, 0, np.where(col[k] >= lvl)[0][-1]] * 2.7 for k in range(nz)]
    assert 0.08 < min(rho_edge) and max(rho_edge) < 0.13, (min(rho_edge), max(rho_edge))
    edge = b1._a_sb_edge(x, sigma, b1._rho_rz({"x1v": r, "dens": dens}))
    assert np.all(np.isfinite(edge))
    assert abs(b1._spike_bubble_amp(edge, k_max=b1.K_MAX_BAND) - 0.1) < dr
