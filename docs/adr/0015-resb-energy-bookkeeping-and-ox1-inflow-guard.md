# The B1 paper-res runaway: resb energy bookkeeping + the ox1 ghost-fed mass reservoir (not radiation)

**Context.** With the P7 chain merged (ADR-0012 wiring, ADR-0014 SI calibration), the full
coupled operator stack (`strang_split + resb + acond + fld + mrad`) on the faithful B1 deck
(`tst/inputs/maglif_b1_sinars.athinput`) ran away at paper resolution 288x4x128: peak density
1.59e9 code (solid Al = 1.0) by t=70 ns, collapse onset t~36-39 ns. Issue #192 hypothesised
radiative collapse (FLD/mrad over-cooling). The red test
(`tst/test_suite/cylindrical/test_verify_maglif_b1_coupled_gpu.py`) asserts bounded peak
density at paper res and gates a 1.5x-refinement consistency leg behind it (ADR-0011: a
runaway-vs-bounded flip is an orders-of-magnitude attribution question, so the convergence
band is deliberately loose: peak amplitude +/-30%, peak timing +/-6 ns).

**Evidence (bisect at paper res, tlim=70 ns, A100; raw artifacts `athenakdev:~/p192/runs/`).**

| config                      | peak rho (code) | verdict                  |
| --------------------------- | --------------- | ------------------------ |
| fld+mrad only               | 15.0            | bounded, gentle          |
| acond only                  | 15.1            | bounded, gentle          |
| resb only                   | 1.0e9           | RUNAWAY — the driver     |
| resb+acond+fld (no mrad)    | 1.0e9           | == resb-only to 4-5 digits |
| resb only + energy fix      | 1.0e9           | STILL runaway, same onset |
| resb only + energy fix + ox1 guard | 2.89        | bounded, gentle — GREEN  |

The radiative-collapse hypothesis is **wrong**: radiation (and conduction) alone are bounded
and gentle, and removing mrad from the resb stack changes nothing to 4-5 digits. The
runaway is two stacked bookkeeping defects in the resb coupled path, each independently
fatal at paper resolution:

**Defect 1 — the write-back energy pump.** The #181 coupling `MHD::CoupleResbBphiToB0()`
(`src/mhd/mhd_tasks.cpp`) replaced `b0.x2f` with the RKL2-diffused `bphi` while leaving the
total energy `u0(IEN)` unchanged, so the next ConsToPrim recomputed
`e_int = E - KE - B^2/2` with the field-energy change billed to the gas with the WRONG sign:
cells the driven field diffuses INTO are cooled by -dB^2/2. In the cold liner skin and the
tenuous vacuum gap (B^2/2 >> e_int) this drove `e_int` negative every step; the pressure
floor refilled it, fabricating energy continuously. Signals: etot(resb-only) = 1.5e-2 at
t=24 ns vs 2.0e-6 for rad-only — ~1e4 x more than the drive had delivered (drive scale
~1e-4 at peak current); interior B_phi amplified 25-44x above the boundary drive value
while the boundary value itself tracked mu0*I/2*pi*r correctly.

**Defect 2 — the ox1 ghost-fed mass reservoir.** With the energy pump fixed (commit
`53fd9f11`), the fixed resb-only probe STILL ran away with the same t~36-39 ns onset
(rho_max 1.0e9, mass x108 by t=51 ns) — but with etot now bleeding negative (the dropped
Ohmic heat, see trade-off below) instead of pumping positive, isolating the second defect.
Radial profiles show the mechanism: the boundary B_phi is correct, but magnetic pressure
raises an inward wind in the vacuum gap (outer-cell v_r reaches -1.05 by t=24 ns, -1.23 by
t=36 ns) and the zero-gradient hydro ghosts (`MagLIFBCs`, `src/pgen/maglif.cpp`) mirror that
wind back into the domain as fresh mass and momentum. The ghost density tracks the rising
outer cell (x600 by t=36 ns), the wind self-amplifies, flux-compresses interior B_phi to
~5x above even the full-penetration Ampere bound, and snowplows the liner: total mass grew
x77,000 by 70 ns pre-fix. A zero-gradient ghost at an open boundary is an unbounded
reservoir the moment the boundary-adjacent flow turns inward.

**Guarded probe (both fixes, resb-only, paper res, 70 ns):** rho_max 2.89, total mass
+0.016% (vs +0.1% for rad-only's own creep), etot +3.0e-4 — positive and at the drive
scale — R_liner 3.146 at 70 ns vs rad-only's 3.119 (comparable implosion pace), div(B)
3.5e-11. Both defects were individually fatal; both fixes together are bounded and
physical.

**Decision (two gated changes, committed defaults byte-identical).**

1. **Energy-consistent write-back** (commit `53fd9f11`): `CoupleResbBphiToB0()` now updates
   `u0(IEN) += 0.5*(b_new^2 - b_old^2)` per cell, making `e_int` invariant under the swap.
   Field energy a cell gains arrives via the operator's transport — the circuit does the
   work at the driven boundary — not billed to the local gas. Gated inside `resb_couple_b0`,
   so the operators-OFF baseline is untouched.
2. **ox1 inflow guard** (commit `01abd6cf`, `<problem> ox1_inflow_guard`, default off): a
   boundary column whose last interior cell moves inward gets static vacuum ghosts
   (rho = d_vac, v = 0, e_int = p0/(gamma-1), magnetic energy from the just-filled drive
   faces); outflowing columns keep the zero-gradient copy, so the open boundary still
   vents. Scalars are zeroed; in tabulated_3t runs scalar 0 (e_ele) edge-clamps at the
   table floor, exactly how the below-floor vacuum gap is already handled. Enabled via
   args in the coupled test, which defines the #192 configuration.

**Trade-off: dropped Ohmic heat.** The energy-consistent write-back conserves
gas-internal energy but DROPS the net resistively-dissipated field energy instead of
depositing it as eta*J^2 heat: the ADR-0009 RKL2 composite superstep exposes only the
end-to-end bphi update, not the transport/dissipation split. The omission is one-signed
(loses energy — stabilising), visible as the negative etot drift in the fixed probe. The
faithful deposit (to electrons, ADR-0003; the non-split path's `OhmicEnergyFlux` at
`src/mhd/mhd_tasks.cpp:507` is the conservative reference, itself currently gated on
ideal EOS) is follow-up #193.

**Non-findings (recorded so they are not re-investigated).**

- **Radiation is innocent.** fld+mrad alone is bounded and gentle (peak rho 15.0); the #192
  radiative-collapse hypothesis is dead.
- **RKL2 stability was never the problem.** "Feed the parabolic dt into NewTimeStep" is not
  needed: the super-time-stepper is unconditionally stable and converged; the runaway was
  energy/mass bookkeeping around it, not in it.

**Consequences.** The pre-fix coupled-stack results at reduced grid — including the
celebrated "75x growth / 1.58 mm" amplitude — are energy-pump contaminated and must not be
defended; the honest coupled growth number is re-derived from the post-fix green run (the
#120 gate's job). The guard is opt-in per run; decks whose outer boundary is meant to feed
mass (none today) simply leave it off.

---

## Addendum (#192, 2026-06-16): Defect 3 — the resb div(B) write-back, and a grid-convergence finding

Re-anchoring the coupled gate to the radiation-OFF stack (resb + acond + guard;
FLD/mrad deferred to #194) and running the **grid-convergence leg for the first time
NaN-clean** exposed a **third** defect in the same `CoupleResbBphiToB0()` write-back —
distinct from Defects 1–2, which both hold (mass flat, etot bounded on every leg).

**Defect 3 — the resb div(B) write-back.** `CoupleResbBphiToB0()` overwrote the staggered
face field `b0.x2f` **per phi-slice** (`b2f(m,k,j,i) = bphi(m,0,k,j,i)`), OUTSIDE the
constrained-transport curl that keeps div(B)=0. The write touches only the x2 (phi) faces,
so in the cylindrical finite-volume divergence it changes only the phi term
`(Face2Area/Vol)·(B_phi(j+1) − B_phi(j))` — i.e. it is divergence-free **iff the applied
ΔB_phi is uniform in phi**. The per-slice write was div-free only while `bphi` stayed
exactly phi-uniform; at the 1.5×-refined grid (432×4×192, 9 blocks) a sub-machine phi
asymmetry crept into the diffused `bphi`, the per-slice write seeded div(B)≠0, and CT then
faithfully **preserved and grew** it: div(B) 1e-11 → 0.16 → NaN at t≈69 ns, the **leading**
indicator (it ran ~10 orders hot before ρ departed), not a symptom of compression. The
paper-res leg stayed clean only because its column was phi-uniform to round-off.

**Decision (gated change #3, default byte-identical).** `CoupleResbBphiFromB0/ToB0` now
operate on the **phi-AVERAGE** of the column: the copy-in seeds every phi slice with the
phi-mean of `b0.x2f` (so the operator diffuses an exactly axisymmetric field), and the
write-back applies a **phi-UNIFORM increment** `Δ = mean_j(bphi) − mean_j(b0.x2f)` to every
x2-face of the (r,z) column (the active lower faces plus the je+1 top face), billing each
cell the magnetic-energy change of its own face. Because Δ is phi-uniform the discrete
`(1/r) dB_phi/dφ` is unchanged, so **div(B) is preserved by construction** — independent of
*why* the per-slice field developed phi structure. The physical (phi-mean) resistive
diffusion is kept; only the spurious phi noise is dropped. This is the axisymmetric
projection the operator's own header already assumes ("B_phi does NOT enter div(B) for an
axisymmetric column"). For an already-phi-uniform column Δ reduces to each slice's own
`(bphi − b2f)`, so the paper-res leg and the maglif IC are unchanged to round-off, and the
operators-OFF baseline is untouched (the path is gated on `resb_couple_b0`).

Pinned by a CPU unit test (`resb_divb_couple_test`): seed a div-free axisymmetric `b0`,
populate `bphi` with an axisymmetric increment plus a zero-mean phi perturbation, call the
real `CoupleResbBphiToB0()`, assert div(B) unchanged — RED (max|div B| 0 → 0.2) with the
per-slice write, GREEN (→ 0) with the phi-uniform-delta write. The integration gate
(`test_verify_maglif_b1_coupled_gpu`) now binds **max|div B| < 1e-6** on both legs (read
from the run history): paper 4e-16, refined 2.4e-13 — both clean, the runaway eliminated.

**Consequence — rho=2.89 is the VALID radiation-OFF PAPER-RES density** (resbguard/reduced.json;
r_liner 3.146 matches this ADR verbatim; reproduced by the post-fix leg-1 at 2.892). A prior
session wrongly tagged it NaN-contaminated; only the COUPLED "75× / 1.58 mm / ~14×" figures
are contaminated (the FLD bug #194). 2.89 was never a coupled/NaN number.

**Open finding — the implosion is NOT grid-converged (#195).** With the refined leg finally
clean, it reveals a genuine resolution sensitivity, not a numerical defect: ρ_max 2.89 (paper)
vs **16.1** (refined), seeded-mode `a_outer` peaks 13 ns apart (t=70 vs t=57, paper still
pre-stagnation while refined is past hard stagnation). div(B) clean and mass/etot conserved on
both legs. The paper-res ρ=2.89 is an under-resolved implosion; the converged answer needs a
finer base grid or AMR on the stagnation region. **#192 stays OPEN** on its grid-convergence
acceptance criterion; the convergence study is tracked as **#195**, and the convergence band in
the gate is REPORTED (non-binding) pending a converged regime. Full-coupled (FLD+mrad)
re-enable remains gated on **#194**.

## Addendum 2 (#195 follow-up, 2026-06-18): the converged regime is established — the gate band is now BINDING on refined↔2×

The prior addendum (#192, 2026-06-16) left the gate's grid-convergence band **REPORTED (non-binding) "pending a
converged regime."** The **#195 same-build bracket** (`athenakdev:~/p192/runs/bracket195`,
all three legs the *same* CUDA build, radiation-OFF stack) supplies it:

| leg | grid | ρ_max [code] | seeded-mode peak | t_peak | max\|div B\| |
| --- | --- | --- | --- | --- | --- |
| paper   | 288×4×128 |  2.892 | 0.0400 mm | 70 ns | 4.1e-16 |
| refined | 432×4×192 | 16.106 | 0.0275 mm | 57 ns | 2.4e-13 |
| 2×      | 576×4×256 | 16.089 | 0.0255 mm | 54 ns | 4.3e-13 |

Refining 432 → 576 moves ρ_max by **0.11 %** (16.106 → 16.089), the seeded-mode peak by
7.8 %, and its timing by one 3-ns snapshot — the refined and 2× grids **agree within band**.
The paper grid is the outlier (ρ 2.89, 82 % from refined): 288×4×128 under-resolves the
stagnation. This is not a numerical defect — div(B) clean and mass/etot conserved on all
three legs.

**Decision.** `test_verify_maglif_b1_coupled_gpu` now **BINDS** grid convergence on the
**refined↔2× pair** via a shared verdict (`maglif_grid_convergence.grid_convergence_verdict`;
bands `CONV_RHO_RTOL = 0.05` / `CONV_AMP_RTOL = 0.15` / `CONV_TPEAK_TOL = 6.0 ns`), CPU-unit-
tested against the bracket data (`test_unit_maglif_grid_convergence_cpu`, red→green). Paper-288
stays in the gate as the **compression-runaway** red→green anchor (ρ→1e9 before the fix) but is
**excluded from the binding pair**; its under-resolution is REPORTED. This closes #192's last
open acceptance criterion ("grid convergence REPORTED, not binding").

**Honest scope.** This is a **two-grid (Cauchy-style) agreement** between successive
refinements — a standard production convergence gate — **not** a formal Richardson
order-of-accuracy proof (no convergence order *p* is fit; that needs ≥3 grids). The bands are
calibrated on this single same-build bracket and the radiation-OFF stack; they will need
re-derivation when the physics stack changes (notably when FLD+mrad re-enable under **#194**).
#192's grid-convergence AC is binding + green on the CPU verdict, pending a GPU validation run
of the re-pointed three-leg gate; the bracket itself was the **#195** study deliverable, so
#195 can close on this. The paper 288×4×128 grid (the FLASH-paper resolution) remains the
honest comparison point for paper-vs-AthenaK figures and is unaffected by this gate decision.


## Addendum 3 (#291, 2026-12-17): the faithful B1 deck enables the ox1 inflow guard

**Finding.** The guard stayed opt-in (default off, "decks whose outer boundary is meant to
feed mass (none today) simply leave it off"), and the faithful B1 deck
(`tst/inputs/maglif_b1_sinars.athinput`) left it off so that its operators-OFF baseline
stayed byte-identical. That deck then showed Defect 2 without any operator: the ideal-MHD
drive alone raises the inward vacuum-gap wind, and the zero-gradient ox1 ghosts feed it.
Reproduced on an A100 (main de778d0c, guard off) bit-for-bit against the #214 capture:
total mass +0.2 % at 63 ns, +10.9 % at 114 ns, 2.6x by 130 ns; the gap density at
57 ns is 20x `d_vac` (7.4e-4 vs 3.7e-5 code) and keeps rising, so the "vacuum" the MRT
interface sees is a growing snowplowed layer. The same deck with
`problem/ox1_inflow_guard=true` keeps the gap at `d_vac` and conserves mass to
+0.057 % at 114 ns (+0.089 % at 130 ns). The remaining drift is a slow monotone gain (floors, or a
residual LLF inflow through the static v = 0 ghost; not yet attributed, #327), 120x
smaller than the guard-off gain at 114 ns.

**Root cause.** A zero-gradient (outflow) copy of the conserved hydro state at a boundary
whose adjacent flow turns inward is an unbounded mass source: the ghost reproduces the
interior cell's density and inward momentum every stage, so the LLF mass flux through the
face is the full interior `rho*v_r`, supplied from outside the domain. The circuit drive
makes this inevitable at the driven face: the magnetic pressure pushes the gap plasma
inward from t = 0. Nothing in the drive or the field BC is wrong (the B_phi ghost is the
exact `mu0 I / 2 pi r`); the hydro ghost is.

**Decision.** The faithful B1 deck sets `ox1_inflow_guard = true`. The code default stays
off (the other maglif decks are unchanged by this decision; whether they need the guard
is a per-deck question, tracked in #327). The B1 GPU test binds total-mass
conservation, `max |M(t) - M(0)| / M(0) < 0.2 %` over the whole run, on both the seeded
run and the pert_amp = 0 control (guard off crosses 0.2 % by about 63 ns), so a deck or BC change that reopens the
reservoir fails at once. The oracle is the initial mass (a conserved-quantity identity),
not a captured number.

**Cost.** With the gap at its intended `d_vac` instead of a ghost-fed 20x denser layer, the
vacuum Alfven speed is about 4.5x higher and the CFL step about 4x smaller (dt 1.5e-3 vs
7.7e-3 ns at 57-70 ns). The guard-off run was cheap only because of the spurious mass.
The B1 GPU test takes correspondingly longer.

**Consequence for the B1 baseline.** The #214 baseline (t <= 115 ns) was captured on the
mass-gaining run. It is recaptured once with the guard on, at the end of the #325 train,
and every moved value is listed in the #291 PR.

**Consequence for the growth gate (#292).** With the guard on, the old gate (a_outer,
the mode-4 Fourier amplitude of the outer half-max interface, peak over the whole run
> 1.5x) reaches only 1.9x before stagnation: the outer half-max interface loses the seed
at about 36-39 ns, when the surface first moves outward, and the fundamental then
carries little of the interface structure. The old pass rested on post-stagnation and
mass-gaining samples. Following the owner's decision on #292, the gate now uses the
run-in window found from the solution (the inner face has not yet come within 2 cells of
the axis), checks mass conservation over the same window, and measures a_sb (the
band-limited radiograph spike-bubble amplitude, which is what Sinars measured). The
growth must exceed half the e-folds of the committed Sinars Series-1 curve. Guard-on
A100 run: window t <= 120 ns, a_sb 0.0203 -> 0.522 mm = 25.8x, against a floor of
6.8x.
