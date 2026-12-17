#!/usr/bin/env python3
"""Re-extract the B1 Sinars experiment series from figures/sinars_mrt_growth_rate.png (#338).

digitize_v2.py block D calibrated the x axis as pixel 99.5 -> 0 ns, 530 -> 60 ns
(7.175 px/ns).  The figure's own tick marks are at columns 113/230/348/465/583 for
0/20/40/60/80 ns (5.875 px/ns), so every time it produced was 1.88 + 0.8195 t_true.  Its
colour mask also caught two of Sinars's SIMULATION squares (lighter blue, filled).

This script:
  1. measures the axis calibration from the figure itself (x tick marks under the x
     spine; y decade ticks left of the y spine) and prints it;
  2. labels the pure-blue experiment '+' markers (7x7 px, low fill) apart from the
     filled simulation squares and the legend marker;
  3. prints each '+' at the measured calibration next to the radiograph time stated in
     Ellison et al. arXiv:2504.10760 SS3.1 ("30.5, 42.7, 45.8, 57.0, 63.6, 67.7, 79.0, and
     83.0 ns", plus the t = 0 pre-shot value) and writes extracted_points_v4.json.

Run from this directory:  python3 fix_b1.py
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

FIG = os.path.join("figures", "sinars_mrt_growth_rate.png")
PAPER_TIMES_NS = (0.0, 30.5, 42.7, 45.8, 57.0, 63.6, 67.7, 79.0, 83.0)


def main():
    rgb = np.asarray(Image.open(FIG).convert("RGB")).astype(int)
    gray = np.asarray(Image.open(FIG).convert("L")).astype(int)
    dark = gray < 120

    # x axis: the spine is the lower-half row with the most dark pixels; ticks hang below.
    spine_row = max(range(gray.shape[0] // 2, gray.shape[0]), key=lambda r: dark[r].sum())
    xt = np.where(dark[spine_row + 2:spine_row + 6].sum(0) >= 3)[0]
    assert len(xt) == 5, xt                       # 0, 20, 40, 60, 80 ns
    px_per_ns = (xt[-1] - xt[0]) / 80.0
    # y axis: major decade ticks (1, 0.1, 0.01 mm) are the rows dark in the 2 columns
    # just left of the spine but not in the minor-tick columns further right.
    spine_col = max(range(gray.shape[1] // 2), key=lambda c: dark[:, c].sum())
    yt = np.where(dark[:, spine_col - 4] & dark[:, spine_col - 3])[0]
    assert len(yt) == 3, yt
    px_per_dec = (yt[-1] - yt[0]) / 2.0
    print(f"x ticks {[int(v) for v in xt]} -> {px_per_ns:.4f} px/ns, t=0 at column {xt[0]}")
    print(f"y decade ticks {[int(v) for v in yt]} -> {px_per_dec:.2f} px/decade, 1 mm at row {yt[0]}")

    def t_of(px):
        return (px - xt[0]) / px_per_ns

    def a_of(py):
        return 10.0 ** (-(py - yt[0]) / px_per_dec)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lab, n = ndimage.label((b > 150) & (r < 90) & (g < 90))
    plus, squares = [], []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < 8:
            continue
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        fill = len(xs) / (w * h)
        pure = rgb[ys, xs, 0].mean() < 20          # '+' is pure (0,0,255); squares are lighter
        pt = (round(float(t_of(xs.mean())), 2), round(float(a_of(ys.mean())), 4))
        (plus if (pure and fill < 0.4 and w == h == 7) else squares).append(pt)
    plus.sort()
    # The legend's '+' sits at t ~ 0.3 ns, a ~ 0.41 mm (above the data).
    plus = [p for p in plus if not (p[0] < 5.0 and p[1] > 0.1)]
    print("simulation squares caught by the v2 colour mask:", sorted(squares))
    assert len(plus) == len(PAPER_TIMES_NS), plus
    rows = []
    for (t, a), tp in zip(plus, PAPER_TIMES_NS):
        print(f"  '+' at t = {t:6.2f} ns (paper {tp:5.1f}, diff {t - tp:+.2f})  a = {a:.4f} mm")
        assert abs(t - tp) < 0.5
        rows.append({"t_ns": tp, "t_ns_extracted": t, "amp_mm": a})
    out = {"B1_single_mode_amplitude": {
        "figure": os.path.basename(FIG), "x_axis": "time (ns)",
        "y_axis": "mode amplitude (mm, log)", "series": "experiment (blue '+')",
        "calibration": {"x_tick_cols_0_20_40_60_80ns": [int(v) for v in xt],
                        "y_decade_rows_1_0.1_0.01mm": [int(v) for v in yt]},
        "excluded_simulation_squares": sorted(squares),
        "note": "#338: re-extracted with the figure's own tick calibration; t_ns = the "
                "radiograph time stated in Ellison 2025 SS3.1 (t_ns_extracted agrees to "
                "<0.2 ns); supersedes extracted_points_v3.json B1_single_mode_amplitude",
        "points": rows}}
    with open(os.path.join("extracted", "extracted_points_v4.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote extracted/extracted_points_v4.json")


if __name__ == "__main__":
    main()
