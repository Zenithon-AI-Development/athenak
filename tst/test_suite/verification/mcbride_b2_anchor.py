"""
McBride 2012 B2 multi-mode MRT *soft quantitative* anchor reductions (issue [B2-S2]/#155).

Part of the quantitative-anchoring substrate (PRD #138, ADR-0008).  Ellison benchmark 2 is
a QUALITATIVE morphology benchmark (the binding gate is the Stage-1 signature test,
``cylindrical/test_verify_maglif_b2_ellison_cpu.py`` / #163): there is no published
amplitude-vs-time curve to digitize, and absolute-time comparison is explicitly disclaimed
by the authors (shot-to-shot drive-timing scatter).  The correct *quantitative* anchor is
McBride's own fit laws vs convergence, stated in the paper text / Fig. 7 printed fits:

  * growth fraction  ``(R_spike - R_bubble) / (R0 - R_bubble)``  in **[0.05, 0.15]**
    (McBride 2012 text), with ``R0 = R_outer(0)`` the initial outer-liner radius,
    ``R_bubble`` the dominant-bubble edge and ``R_spike`` the centre of mass of the
    trailing spike structure of the driven (liner/vacuum) interface (McBride's own
    bulk definitions, #263 -- :func:`bulk_spike_bubble`; the earlier raw
    ``max``/``min`` extrema, :func:`outer_surface_extrema`, are kept as a diagnostic);
  * amplitude(um) ``= 450*x - 90`` and wavelength(um) ``= 750*x`` (Fig. 7a/b fits),
    with the dimensionless convergence ``x = 1 - R_bubble/R_outer(0)``.

These are *stated published laws*, not figure-digitized points (ADR-0008: never fabricate
points/tolerances).  This module holds the pure reductions so they are unit-testable
without running a simulation; the law COEFFICIENTS live in the committed ground-truth
datum file (``ground_truth/b2_multimode_mrt_mcbride_2012.json`` -> ``fit_laws`` block,
reachable via ``GroundTruthOracle.meta("B2")``) so there is one provenance-tagged source
of truth.  Per the issue these anchors are SOFT (report-only): a persistent miss is
reported (scorecard + overlay) and escalated as a "needs investigation" note -- not a fail
(FLASH matched B2, so a miss is a diagnostic signal about our setup, not a regression).
"""

import math

import numpy as np


def band_limit(rz, k_max):
    """Truncate a periodic axial trace to modes ``k <= k_max`` cycles across the domain.

    Mirror of the #212 B1 fix: a radiograph cannot resolve structure finer than its own
    spatial resolution, so a synthetic spike/bubble excursion compared against it must be
    band-limited the same way -- otherwise (max - min) also counts grid-seeded modes,
    which grow like sqrt(k) and strengthen with every refinement.  NaN zones (failed
    interface finds) are filled by periodic interpolation first so the transform stays
    well-posed (the axial domain is periodic by construction).
    """
    r = np.asarray(rz, dtype=float)
    good = np.isfinite(r)
    if not np.any(good):
        return r
    if not np.all(good):
        idx = np.arange(r.size, dtype=float)
        r = np.interp(idx, idx[good], r[good], period=float(r.size))
    f = np.fft.rfft(r)
    f[int(k_max) + 1:] = 0.0
    return np.fft.irfft(f, n=r.size)


def outer_surface_extrema(r_out, k_max=None):
    """Return ``(R_spike, R_bubble)`` = (max, min) of the finite outer-interface radii.

    DIAGNOSTIC ONLY -- not McBride's statistic (#353).  McBride 2012 (PRL 109, 135004,
    p. 4) locates the bubble at "the steep density gradients ... of the dominant MRT
    bubbles" and the spike at "the center-of-mass of the MRT spike structure that trails
    the bubbles"; :func:`bulk_spike_bubble` is that reduction.  A max(r) spike is not a
    centre of mass.  The max/min here also do not converge with the grid on the Ellison
    B2 deck (#315 seed, 3 PRNG seeds, reference/b2_grid_study_353.json): at x = 0.10 the
    growth fraction from them is 0.266, 0.312, 0.396 at 64x48 / 128x96 / 256x192
    (convergence ratio 1.8: divergent), while the same max/min restricted to k <= 24
    converge monotonically there (0.266, 0.315, 0.333; apparent order 1.4).  So at
    x = 0.10 the divergence comes from the k = 25-53 part of the instrument band, which
    each refinement resolves further (the 30 um band edge has 3.6 cells per wavelength at
    256x192).  At x = 0.05 and 0.15 the k <= 53 triple is oscillatory, not convergent.

    ``r_out`` is the per-axial-zone driven (liner/vacuum) interface radius r(z) (the same
    half-max crossing the Stage-1 test reduces); NaNs (zones with no resolved interface)
    are ignored.  Returns ``(nan, nan)`` if nothing is finite.

    With ``k_max`` set (#229, mirroring #212) the trace is first band-limited to
    ``k <= k_max`` cycles across the periodic axial domain, so the extrema count the
    seeded modes and their resolvable harmonics but not grid-scale structure the
    radiograph (McBride 2012: 15 um spatial resolution) could never have seen.
    """
    r = np.asarray(r_out, dtype=float)
    if not np.isfinite(r).any():
        return float("nan"), float("nan")
    if k_max is not None:
        r = band_limit(r, k_max)
    good = np.isfinite(r)
    return float(np.max(r[good])), float(np.min(r[good]))


# Dominance sharpening for the bubble-edge mode weights (#263): w_k ~ |A_k|^(2*p).  A
# mode that clearly dominates gets weight ~1 (the single-mode answer); near-tied modes
# share the weight, so the edge varies CONTINUOUSLY as their amplitudes cross instead of
# jumping when an argmax flips (a 1 % amplitude jitter on a 19-mode surface moves a
# blended edge by ~0.05 rms at most, an argmax edge by up to 1.5 rms).  The weight
# floor and a trough appearing in a low-pass are small residual steps (~0.01 a).
DOMINANCE_POWER = 4
WEIGHT_FLOOR = 1.0e-3      # modes below this weight share are dropped (cost only)


def mode_spectrum(r_out, k_max=None):
    """``(ks, amps)``: one-sided axial mode amplitudes of a periodic trace (#263).

    Modes ``1 <= k < n/2`` (the Nyquist bin, whose rfft magnitude is not doubled like
    the others and which is a grid zigzag anyway, is excluded), optionally capped at
    the instrument band ``k <= k_max``.  NaN zones are periodically interpolated.
    Empty arrays if nothing is finite.
    """
    r = np.asarray(r_out, dtype=float)
    if not np.isfinite(r).any():
        return np.zeros(0, dtype=int), np.zeros(0)
    r = band_limit(r, r.size)                       # NaN fill only (no truncation)
    n = r.size
    amps = 2.0 * np.abs(np.fft.rfft(r - np.mean(r))) / n
    ks = np.arange(amps.size)
    keep = (ks >= 1) & (2 * ks < n)
    if k_max is not None:
        keep &= ks <= int(k_max)
    return ks[keep], amps[keep]


def dominant_mode(r_out, k_max=None):
    """Dominant axial mode number (argmax of :func:`mode_spectrum`; 0 if flat)."""
    ks, amps = mode_spectrum(r_out, k_max)
    if amps.size == 0 or amps.max() <= 0.0:
        return 0
    return int(ks[np.argmax(amps)])


# Smallest axial mode that counts as an MRT bubble train (#263): k = 1 is the whole box
# (one trough, no average over bubbles, set by the box length rather than by MRT);
# McBride's wavelength law 750x um puts the dominant MRT mode at k >= 2 over 1.6 mm for
# every x in the validity window.
K_MIN_BUBBLE = 2


# The bubble SHAPE of a dominant mode k is carried by k and its first harmonics; the
# edge is read on the trace low-passed to k' <= BUBBLE_HARMONICS * k (#263 review):
# a min over the full instrument band would always pick up in-band grid noise (biasing
# the edge deep), while a read at the low-pass trough position alone misses a bubble
# that a harmonic has moved or deepened.
BUBBLE_HARMONICS = 3


def _bubble_edge_at_mode(r, k, k_top):
    """Mean over the dominant-k bubbles of the deepest radius near each tip.

    Bubble tips are LOCATED as the troughs of ``r`` low-passed to ``k' <= k`` (one per
    wavelength); each bubble's edge is the minimum, within a quarter wavelength of its
    tip, of ``r`` low-passed to ``k' <= min(BUBBLE_HARMONICS * k, k_top)`` (the bubble
    shape: the mode and its first harmonics, inside the instrument band ``k_top``); the
    bubbles are averaged.
    """
    n = r.size
    smooth = band_limit(r, int(k))
    tips = np.where((smooth < np.roll(smooth, 1)) & (smooth <= np.roll(smooth, -1)))[0]
    shape = band_limit(r, min(BUBBLE_HARMONICS * int(k), int(k_top)))
    if tips.size == 0:
        return float(np.mean(shape))
    half = max(int(n // (4 * int(k))), 1)
    offs = np.arange(-half, half + 1)
    return float(np.mean([np.min(shape[(t + offs) % n]) for t in tips]))


def dominant_bubble_radius(r_out, k_max=None):
    """McBride dominant-bubble edge radius (#263).

    McBride 2012 takes the bubble radius at the steep density gradient of the DOMINANT
    MRT bubbles.  For a candidate dominant mode k the bubble tips are located on the
    trace low-passed to ``k' <= k`` (one trough per wavelength); each bubble's edge is
    the deepest radius, within a quarter wavelength of its tip, of the bubble shape
    (the trace low-passed to the mode and its first ``BUBBLE_HARMONICS - 1``
    harmonics, inside the instrument band ``k <= k_max`` and below the grid Nyquist
    zigzag), and the edges are averaged over the bubbles (a bulk average over the
    bubble train, not the single deepest point of the whole surface).  In-band
    structure much shorter than the dominant wavelength is not part of the dominant
    bubbles and is excluded, so grid-seeded noise does not bias the edge deep.

    Which mode is "dominant" is decided continuously: the per-mode edges are averaged
    with weights ``|A_k|^(2*DOMINANCE_POWER)`` over the in-band modes ``k >=
    K_MIN_BUBBLE``, so one clearly dominant mode gives the single-mode answer and
    near-ties do not make the edge jump.

    Returns ``nan`` if nothing is finite; a flat trace returns the mean radius (no
    bubbles: spike == bubble).
    """
    r = np.asarray(r_out, dtype=float)
    if not np.isfinite(r).any():
        return float("nan")
    r = band_limit(r, r.size)                       # NaN fill only
    n = r.size
    k_top = (n - 1) // 2 if k_max is None else min(int(k_max), (n - 1) // 2)
    full = band_limit(r, k_top)                     # instrument band, no Nyquist zigzag
    ks, amps = mode_spectrum(r, k_max)
    keep = ks >= K_MIN_BUBBLE
    ks, amps = ks[keep], amps[keep]
    if amps.size == 0 or amps.max() <= 1.0e-12 * max(abs(float(np.mean(r))), 1.0):
        return float(np.mean(full))
    w = (amps / amps.max()) ** (2 * DOMINANCE_POWER)
    w /= w.sum()
    keep = w >= WEIGHT_FLOOR
    edges = np.array([_bubble_edge_at_mode(r, k, k_top) for k in ks[keep]])
    return float(np.sum(w[keep] * edges) / np.sum(w[keep]))


def spike_com_radius(r, rho_rz, r_out, r_bubble):
    """McBride spike radius: centre of mass of the trailing spike structure (#263).

    The spike structure is the liner material lying radially OUTSIDE the
    dominant-bubble edge ``r_bubble`` and inside the liner/vacuum surface ``r_out(z)``
    (the outermost half-max crossing per axial zone, so all dense material is
    inside it).  Its cylindrical centre of mass is
    ``sum(rho r^2 dr dz) / sum(rho r dr dz)`` over the region
    ``r_bubble < r < r_out(z)``; every cell counts only the covered part of its radial
    extent (weighted by the covered width, placed at the centre of the covered part).
    Clipping at the sub-cell ``r_out(z)`` keeps the measure free of a cell-width bias:
    a flat surface gives exactly ``R_spike == R_bubble``.

    On a smeared (resolved) surface the clip at the half-max ``r_out`` drops the outer
    half of the density transition, so the excursion reads a few % low at coarse
    resolution (~5-7 % at the 64-zone CPU gate, ~1-2 % at 1152; review of #263); it
    converges with refinement.

    ``r`` is the uniform cell-centre radius (nr,), ``rho_rz`` the phi-averaged density
    (nz, nr), ``r_out`` the interface trace (nz,).  NaN ``r_out`` zones contribute
    nothing.  Returns ``r_bubble`` when no material lies beyond it, ``nan`` if
    ``r_bubble`` is not finite.
    """
    if not np.isfinite(r_bubble):
        return float("nan")
    r = np.asarray(r, dtype=float)
    rho = np.asarray(rho_rz, dtype=float)
    top = np.asarray(r_out, dtype=float)
    top = np.where(np.isfinite(top), top, -np.inf)[:, None]        # (nz, 1)
    dr = r[1] - r[0]
    lo = np.maximum((r - 0.5 * dr)[None, :], float(r_bubble))      # (nz, nr)
    hi = np.minimum((r + 0.5 * dr)[None, :], top)
    width = np.clip(hi - lo, 0.0, None)
    rc = np.where(width > 0.0, 0.5 * (lo + hi), 0.0)   # NaN-zone hi = -inf -> no weight
    w = np.where(width > 0.0, rho * rc * width, 0.0)
    m = float(np.sum(w))
    if m <= 0.0:
        return float(r_bubble)
    return float(np.sum(w * rc) / m)


def bulk_spike_bubble(r, rho_rz, r_out, k_max=None):
    """McBride-faithful bulk ``(R_spike, R_bubble)`` of one snapshot (#263).

    ``R_bubble`` = dominant-bubble edge (:func:`dominant_bubble_radius`, dominant modes
    weighted inside the instrument band) and ``R_spike`` = centre of mass of the
    material beyond it (:func:`spike_com_radius`).  Both are bulk measures, so unlike
    the (band-limited) max/min of :func:`outer_surface_extrema` they carry no
    extreme-value inflation from grid-scale structure.  They still follow real
    resolution dependence of the flow: on the Ellison deck the per-zone temperature
    seed itself changes with the grid, and the bulk growth fraction rises with
    refinement too (#263 PR evidence).
    """
    r_b = dominant_bubble_radius(r_out, k_max)
    r_s = spike_com_radius(r, rho_rz, r_out, r_b)
    # A flat surface puts r_b within FFT round-off of r_out; snap that round-off excess
    # to zero so the growth fraction stays nan (0/0), not 1 or 2, before any growth.
    if np.isfinite(r_s) and r_s - r_b <= 1.0e-12 * max(abs(r_b), 1.0):
        r_s = r_b
    return r_s, r_b


def growth_fraction(r_spike, r_bubble, r0):
    """McBride dimensionless growth fraction ``(R_spike - R_bubble)/(R0 - R_bubble)``.

    ``R0`` is the initial outer-liner radius.  The denominator is the bubble's convergence
    distance; before any convergence (``R_bubble == R0``) it is 0 and the fraction is
    undefined -> returns ``nan`` (the caller reports it as not-yet-meaningful rather than
    dividing by zero).
    """
    denom = float(r0) - float(r_bubble)
    if denom <= 0.0:
        return float("nan")
    return (float(r_spike) - float(r_bubble)) / denom


def convergence_x(r_bubble, r_outer0):
    """Dimensionless convergence ``x = 1 - R_bubble/R_outer(0)`` (McBride abscissa)."""
    if float(r_outer0) <= 0.0:
        return float("nan")
    return 1.0 - float(r_bubble) / float(r_outer0)


def linear_law(x, slope, intercept):
    """Evaluate a McBride printed fit law ``slope*x + intercept`` at convergence ``x``."""
    return float(slope) * float(x) + float(intercept)


def in_validity_window(x, laws):
    """Whether convergence ``x`` lies in McBride's measured abscissa domain (#229).

    The [0.05, 0.15] growth-fraction band is stated for the NONLINEAR regime near
    stagnation -- Fig. 7a's data span x in [0.4, 0.95] (the committed
    ``fit_laws["x_valid_range"]``).  Outside that domain the band is not a published
    claim at all (the amplitude law 450x - 90 is even negative below x = 0.2), so a
    comparison there is a category error, not a physics verdict.  NaN -> False.
    """
    lo, hi = laws["x_valid_range"]
    x = float(x)
    if not np.isfinite(x):
        return False
    return lo <= x <= hi


def law_implied_growth_fraction(x, laws, r0_um):
    """The growth fraction McBride's OWN fit laws imply at convergence ``x`` (#229).

    growth fraction = amplitude / distance moved = (450x - 90) / (r0_um * x), with
    ``r0_um`` the initial outer-liner radius in um.  Inside the validity window this
    lands in the published [0.05, 0.15] band (self-consistency); at shallow convergence
    it falls far below the band (and is negative below x = 0.2), which is WHY an
    out-of-window band comparison cannot be met even by the reference data themselves.
    Returns ``nan`` for ``x <= 0`` (no convergence -> fraction undefined).
    """
    x = float(x)
    if not np.isfinite(x) or x <= 0.0:
        return float("nan")
    amp = laws["amplitude_um"]
    return linear_law(x, amp["slope"], amp["intercept"]) / (float(r0_um) * x)


def fit_laws(meta):
    """Pull the committed B2 ``fit_laws`` block from a ``GroundTruthOracle.meta("B2")``.

    Returns the raw dict (``{"amplitude_um": {slope, intercept}, "wavelength_um": {...},
    "x_definition", "growth_fraction_band", "source"}``) so the benchmark and the
    component test read the SAME committed coefficients.  Raises ``KeyError`` if absent.
    """
    return meta["fit_laws"]


def grid_convergence_index(f_coarse, f_medium, f_fine, r=2.0, fs=1.25):
    """Three-grid Richardson analysis and Grid Convergence Index (#353).

    The ASME procedure (Celik et al. 2008, J. Fluids Eng. 130, 078001, Eqs. 1-6; Roache
    1998) for a constant refinement ratio ``r > 1``: with ``e21 = f_medium - f_fine`` and
    ``e32 = f_coarse - f_medium`` the convergence ratio ``R = e21/e32`` (Stern et al.
    2001) classifies the triple as monotone (0 < R < 1), oscillatory (R < 0) or
    divergent (R >= 1).  ``e21 = 0`` or ``e32 = 0`` is ``indeterminate`` (two equal
    solutions carry no order information).  For monotone convergence the apparent order
    is ``p = ln(1/R)/ln r``, the extrapolated value ``f_ext = (r^p f_fine - f_medium) /
    (r^p - 1)`` and the fine-grid index ``GCI = fs |e21/f_fine| / (r^p - 1)`` with the
    three-grid safety factor ``fs = 1.25``.  Returns a dict with ``ratio``, ``kind`` and
    ``p``, ``f_ext``, ``gci`` (NaN unless monotone).  Raises ``ValueError`` for a
    non-finite value or ``r <= 1``.
    """
    vals = [float(f_fine), float(f_medium), float(f_coarse), float(r)]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"grid_convergence_index: non-finite input {vals}")
    if r <= 1.0:
        raise ValueError(f"grid_convergence_index: refinement ratio r = {r} must be > 1")
    f1, f2, f3 = vals[:3]
    e21, e32 = f2 - f1, f3 - f2
    nan = float("nan")
    out = {"ratio": nan, "kind": "indeterminate", "p": nan, "f_ext": nan, "gci": nan}
    if e21 == 0.0 or e32 == 0.0:
        return out
    ratio = e21 / e32
    out["ratio"] = ratio
    if ratio < 0.0:
        out["kind"] = "oscillatory"
        return out
    if ratio >= 1.0:
        out["kind"] = "divergent"
        return out
    p = math.log(1.0 / ratio) / math.log(r)
    rp = r ** p
    out.update(kind="monotone", p=p, f_ext=(rp * f1 - f2) / (rp - 1.0),
               gci=fs * abs(e21 / f1) / (rp - 1.0) if f1 != 0.0 else nan)
    return out
