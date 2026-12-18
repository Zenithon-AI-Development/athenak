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


## Addendum 3 (#280, 2026-12-17): the deposit is now local Ohmic heat (opt-in `resb_heat_face_split`)

**Problem.** The #193 deposit `q = ½(b_old² − b_new²)` per cell is Ohmic heating **minus** the
Poynting-flux divergence. The total is right; the local split is not. Cells the field diffuses
into are cooled. In a decaying two-mode Bessel field the #193 heat follows `J1²` where the
physical heat follows `J0²`: the relative L1 error is 1.4, and the heat is negative where `|B|`
grows.

**Decision.** `<mhd> resb_heat_face_split` (default off, so the #193 deposit is byte-identical;
it needs `resb_couple_b0` and `resb_deposit_heat`).

1. *Stage weights.* For a linear operator the RKL2 step is one weighted sum of stage actions:
   `B_new − B_old = dt Σ_k w_k M(Y_k) = dt M(Ȳ)`, with `Ȳ = Σ_k w_k Y_k` and weights from the
   same recursion as the stages (`parabolic::RKL2IncrementWeights`, Meyer, Balsara & Aslam
   2014 coefficients; `Σ w_k = 1`). `OperatorSplitStep` returns `Ȳ` on request. The fluxes of
   `Ȳ` are the time-integrated fluxes of the super-step.
2. *Exact face split.* With `B̄ = (B_old + B_new)/2`, each cell's field-energy change is
   `B̄ ΔB = ½(B_new² − B_old²)`. Each face moves energy `c_L`, `c_R` into its two cells; the
   loss `L_f = −(c_L + c_R) = dt η_f J_f(Ȳ) J_f(B̄) r_f Δr` is the face's time-integrated
   Ohmic heat. Each cell gets half of each face loss (the axis face of the curl form gives its
   whole loss to the axis cell: there is no Poynting flux through r = 0). The rest is the face
   Poynting flux, so `Σ V (ΔE_B + q)` = boundary Poynting flux to round-off. For the
   constant-η finite-volume form the face/centre split is `η(B′² + B²/r²)`; a flux-form term
   `(1/r) d_r(η B²)` makes it `η J_z²` (it moves heat only).
3. *Exact increment.* The RKL2 identity `B_new − B_old = dt M(Ȳ)` holds only to about
   `s² ε` (round-off of the s-stage recursion). The step rewrites `B_new := B_old + dt M(Ȳ)`,
   so the closure is round-off for any stage count; on a uniform mesh the field changes by O(`s² ε`).
4. *Positivity repair.* `J_f(Ȳ)` and `J_f(B̄)` agree to O(dt²). When the super-step is many
   local diffusion times long (the STS regime, e.g. a steep η contrast), they can have
   opposite signs at some faces: RKL2 is not L-stable, so its stiff modes do not decay. Within
   one step the Ohmic/Poynting split is only defined to the time error, so moving heat changes
   the discrete Poynting flux, not the total. `RepairOhmicHeat` sets q = 0 in deficit cells
   and scales every positive cell by `(P − D)/P` (P, D: global positive heat and deficit), so
   q ≥ 0 and `Σ V q` is unchanged to round-off. It keeps the shape of the positive heat and
   needs no ghost exchange. A local neighbour-transfer repair was tried and rejected: on the
   stiff legs it was further from the time-resolved profile (L1 0.20/0.23 against 0.13/0.19)
   and cost up to 4 ghost exchanges per sweep. The share `D/P` is recorded
   (`repair_fraction`) and its first use is reported once. On the resolved Bessel legs it is
   1.3e-6, 3.2e-8 and 0 at dt = 2, 0.5, 0.125 (faster than dt²).

**Evidence** (`test_unit_resb_ohmic_split_cpu/_mpicpu`, Layer 1, CPU and A100 GPU): the heat
converges to the closed-form `∫ η J_z² dt` in space (L1 2.4e-3 → 6.6e-4 → 2.1e-4,
64/128/256) and in dt (1.1e-2 → 1.3e-3 → 2.1e-4, dt = 2/0.5/0.125) for both operator forms;
the closure is round-off. Stiff legs: a B_φ bump inside a resistive shell (η × 1e3 on
0.45 ≤ r < 0.7), super-steps of 650 to 65,000 shell cell diffusion times. q ≥ 0 and the
closure is round-off in all of them. Against a time-resolved run of the same interval
(steps of 1e-3) the r-weighted L1 error of the heat profile is 0.13 (dt = 0.5) and 0.19
(dt = 5) at 128 zones; the same total spread uniformly over the shell has 0.70/0.68 and the
#193 deposit 2.3/1.8. At 256 zones the repair rescales 7.9 %, 5.7 % and 3.3 % of the heat
(dt = 0.5, 5, 50). In this regime the field from one RKL2 step is itself off: its total heat
differs from the resolved total by 9 to 19 %. Local heat accurate to the resolved profile
needs super-steps that resolve the local diffusion time.

**Limits.** Not supported on a multilevel (SMR/AMR) mesh (fatal at start-up): the parabolic
ghosts at coarse/fine faces are prolonged with a limiter, so the step is not `dt M(Ȳ)` there.
The FV-form divergence term assumes a constant η (the FV operator is constant-η; variable η
uses the curl form). In the STS regime part of the heat is placed by the global rescale
(reported). The curl-form closure includes the discrete Poynting flux through an outer wall
the field reaches; it is checked only on closed volumes. The maglif B1 deck does not turn the
flag on yet: that is a call for the B1 recapture work (#325), which owns that deck's
baselines.

## Addendum 4 (#276): the coupled numbers above came from a draining outer ghost

Before #276, `ResistiveBphiOperator::ApplyBoundary` filled the outer radial ghost with
`-B_phi(ie-g)`, a Dirichlet B_phi = 0 at the outer face, also in coupled runs
(`resb_couple_b0 = true`). In the circuit-driven B1 deck the outer face carries the drive
field, so resb removed drive B_phi through the outer face every split step. The ohmic
"energy drop" and the coupled-leg trajectories recorded earlier in this ADR (and in the
coupled B1 GPU gates) include that loss, so do not use them as resistive-physics numbers.

From #276 the coupled operator takes its outer ghost from the driven b0 ghost (phi-averaged
`b0.x2f`, refreshed by `CoupleResbBphiFromB0`) on blocks whose outer_x1 face is the user
(circuit) boundary. In `nocurrent` mode it uses the current-free extension
B_g = B(ie) r_ie / r_g. Other faces keep the old fill, so uncoupled runs and the J_1
verification mode are byte-identical. `resb_deposit_heat = true` with a coupled user outer
boundary needs `resb_heat_face_split` (Addendum 3, the local eta_f J_f^2 deposit). The
per-cell #193 deposit is refused there at start-up (FATAL), because it would bill the
circuit's boundary energy to the electrons. The inner ghost on annuli and the
one-substage boundary lag are tracked in #295.

## Addendum 5 (#327, 2026-12-18): the guard stays opt-in; in ideal MHD it cuts the drive

**Question.** #291 showed that the bare zero-gradient ox1 copy (`ox1_inflow_guard = false`,
the code default) feeds mass into the faithful B1 deck. Should the guard become the default
for every maglif deck?

**Audit.** Every committed maglif deck puts R_out inside a tenuous vacuum gap (r_liner <
x1max in all 22 decks); none has material at ox1. Every deck except the two B1 decks
(`maglif_b1_sinars`, `maglif_b1_rz_amr`, which set the key explicitly) runs ideal MHD with
`resb` off. The faithful B1 deck also runs with `resb_operator_split = false`: its gap is
ideal too. Mass change by the end of each deck's own `tlim` (CPU, main 9dbec6cc):

| deck | guard off | guard on |
| --- | --- | --- |
| maglif | +0.005 % | 0 |
| maglif_amr / maglif_uniform | +0.79 % / +0.71 % | +0.20 % / +0.18 % |
| maglif_bz_flux | +1.5 % | +0.09 % |
| maglif_circuit | +73 % | +5.3 % |
| maglif_icf | +2.1 % | +0.15 % |
| maglif_mrt / maglif_mmrt / maglif_rm | +16 % / +16 % / +15 % | +2.0 % / +1.9 % / +1.9 % |
| maglif_rm_anchor | +45 % | +4.6 % |
| maglif_rz_amr / maglif_rz_liner / maglif_rz_smr | +52 % / +10 % / +0.76 % | +4.9 % / +1.6 % / +0.20 % |
| maglif_smoke | +2.3 % | +0.58 % |
| maglif_b4_icf_si (to 40 / 62 ns) | +2.1 % | +0.05 % |

(`maglif_burn_hist` loses 98 % of its mass through ox1 OUTFLOW with either setting; the
guard does not act on outflow.) So the bare copy imports mass on every deck.

**But the guard cuts the drive in ideal MHD.** Two independent checks:

1. *Ampere's law across the gap.* The gap carries no current, so `r B_phi` is uniform from
   the liner surface to the wall. Ratio of `r B_phi` three cells outside the liner to its
   wall value (`maglif_icf`, 1-D, constant current):

   | t | 0.18 | 0.33 | 0.48 | 0.63 | 0.78 |
   | --- | --- | --- | --- | --- | --- |
   | guard on | 0.91 | 0.79 | 0.68 | 0.57 | 0.44 |
   | guard off | 1.24 | 1.15 | 1.02 | 0.67 | 0.67 |

   Neither boundary gives a current-free gap: the bare copy over-drives by about 20 %
   early (ratio above 1: flux compressed by the imported matter) and under-drives late
   about as much as the guard. In the SI deck `maglif_b4_icf_si` (z2173 drive, d_vac =
   1e-4 g/cc, B = 0 in the gap at t = 0) the field does enter with the guard on, a few ns
   late (wall-cell `B_phi` 9.3e-5, 4.3e-3, 3.0e-2, 9.37e-2 code at 4, 8, 12, 20 ns; guard
   off 9.49e-2 at 20 ns), but the liner barely moves (outer radius 2.78 to 2.69 mm by
   20 ns, against 1.02 mm with the guard off).
2. *Thin-shell trajectory* (0-D: `m R'' = -R_out B^2/2 + R_in p_fuel`, `B = I/2 pi R_out`;
   it ignores the finite liner thickness, so it is the fast limit). Mass-centre radius
   deviation from it in units of R0 on `maglif_icf`: at t = 0.42, guard off +0.037, guard
   on +0.18.

**Why.** In ideal MHD `E = -v x B`: the field is frozen to the gap plasma (in 1-D,
`B_phi/(rho r)` is a Lagrangian invariant). As the liner moves in, the gap must gain
magnetic flux through ox1, and in ideal MHD that flux can only arrive carried by inflowing
matter. Static vacuum ghosts pin the boundary density at d_vac, so
only the small mass the Riemann flux carries through the face can bring flux in (wall
`v_r` is about -0.33 code with the guard on in `maglif_icf`); the bare copy lets the flux
in but imports the matter from an unbounded reservoir (in `maglif_b4_icf_si` the liner is
snowplowed to r = 1.05 mm by 18 ns, long before the z2173 current is large). A variant
that pins the density at d_vac but copies the interior velocity throttles the same way
(adversarial review of #327), so the throttle comes from pinning the density, not from the
v = 0 ghost; no ghost-state tweak fixes it. Neither boundary is correct for a
prescribed-current drive through an ideal-MHD vacuum gap.

**The resistive path, before #276.** Until #276 (Addendum 4) the coupled resb outer
ghost was `B_phi = 0` at R_out. The #327 review measured its effect with the guard on
(`maglif_icf`, resb coupled): the wall-cell `r B_phi / (mu0 I/2 pi)` was 0.74 to 0.57
(t 0.15 to 0.9) at `resb_eta` 1e-3 and 0.26 to 0.085 at 1e-2, against 0.98 in ideal MHD.
#276 now gives the coupled operator the driven ghost. Whether the guard with coupled resb
then carries the full drive across the gap is not measured here: check Ampere's law
(`r B_phi` uniform across the gap) on the deck before relying on it.

The bare copy also copies the interior total energy (with the interior `B^2/2`) under a
ghost `B` set to the drive value, which is energy-inconsistent whenever the two differ.

**Decision.**
- The default stays OFF (byte-identical). With the guard on, the CPU fast-tier
  `b2_ellison`, `b4_icf_si`, `icf`, `rm_anchor` and `bz_flux` gates fail because the liner
  no longer converges. Those gates were baselined on the bare copy, whose convergence is
  partly the imported-matter snowplow, so they do not decide which boundary is right; the
  Ampere and thin-shell checks above do, and they reject both.
- `maglif` now WARNS at start-up whenever the guard is on: it throttles the drive in ideal
  MHD, and with resistive transport it is not yet validated. The run is not changed.
- The remaining guard-on mass gain is attributed: the floors play no part (the run is
  bit-identical with `dfloor` 1e-4 and 1e-6), and the gain falls with d_vac
  (`maglif_rz_liner`, t = 0.3: 5.5e-3, 3.4e-3, 2.0e-3 at d_vac = 0.01, 0.005, 0.0025). It
  is the vacuum-density inflow the Riemann flux carries through the face between the
  receding gap and the static ghost.
- The physically correct boundary for an ideal gap (impose the drive's boundary EMF in
  the CT update, or a resistive vacuum gap) is follow-up work; the
  faithful B1 deck's choice (#326) must take this into account.
- Pinned by `test_verify_maglif_ox1_guard_cpu.py` (self-consistency): the ghost-state
  contract on every ox1 column, the default (bit-identical to the bare copy), that the
  guard lowers the imported mass, and that the warning prints with the guard on only.

## Addendum 6 (#295): annulus inner ghost

The antisymmetric inner ghost is the r = 0 axis ghost. On an annulus (x1min > 0) it pins
B_phi = 0 at r_min, which is wrong when an inner conductor carries current, and a coupled
step drained the inner cells (0.22 C R in one leg of `test_unit_resb_driven_outer_cpu.py`).
From #295, with driven ghosts on (`resb_couple_b0 = true`), a block whose inner_x1 face is
a user (driven) boundary at x1min > 0 takes b0's inner ghost (phi-averaged `b0.x2f`),
stored by `CoupleResbBphiFromB0` like the outer one. As at the outer face, other faces
keep the antisymmetric fill, so the axis, other annulus BCs and uncoupled runs are
byte-identical. The per-cell deposit FATAL above also covers a user inner face on an
annulus. Note: the #280 face split is refused on SMR/AMR meshes, so a driven face with
deposit on is not available there yet.

The other two #295 items were already closed by earlier work: the E_z (curl) form for a
radially varying eta is the #207 variable-eta mode, which is on whenever eta is local
(the only path that makes eta vary in space), and the eta J^2 deposit is the #280 face
split. The boundary ghost is b0's value from the end of the previous step, so it lags the
drive by about one step (first order in time through the boundary only, relative size
about dt (dI/dt)/I). This is noted in `CoupleResbBphiFromB0`; no change.

## Addendum 7 (#371): driven ghosts in the coarse array (SMR/AMR)

On an SMR/AMR mesh the resb ghost refresh (`SyncParabolicGhosts`) prolongs the fine
ghosts at coarse/fine faces from the coarse scratch array. The min-mod slope of that
prolongation reads the coarse ghost across a physical face when the c/f face ends on it
(for example a refined z band that reaches the driven outer face r = R). The exchange
fills coarse ghosts only where a neighbour exists, and `ApplyBoundary` filled only the
fine array, so that coarse ghost was never written (zero from the allocation). The
prolonged fine ghosts next to r = R then had a flat radial profile, and the z flux at the
c/f face drained the outer cells (1.3e-3 C R in four super-steps of the SMR leg of
`test_unit_resb_driven_outer_cpu.py`).

From #371, `SyncParabolicGhosts` calls an optional `coarse_physical_bcs` hook between the
coarse exchange and `ProlongateCC`. The resb operator sets it to `ApplyCoarseBoundary`,
which applies the fine rules at the coarse level (as Athena++ applies physical BCs to its
coarse buffer before prolongation), only on faces with no neighbour: a driven radial face
takes the mean of the 2^d fine driven ghosts it covers (the linear interpolation to the
coarse ghost centre, exact for a field linear in r and z); the vacuum (nocurrent) face the
1/r extension at coarse centres; other radial faces the antisymmetric fill; z and phi faces
zero-gradient. `CoupleResbBphiFromB0` now stores b0's driven ghosts on every k row,
ghost rows included, because the corner where a c/f face in z meets the driven face needs
them; the fine stencil never reads those rows, so uniform-grid runs are byte-identical.
Multilevel runs change only where the prolongation read a stale coarse ghost. The hook
is installed for every multilevel resb run, coupled or not, so uncoupled runs change too:
their coarse ghosts at physical radial faces are now the antisymmetric (B_phi = 0 at the
face) value the fine level uses, where before they were stale. This moves the (r,phi) AMR
decks that have outer-radius blocks next to an x2 fine/coarse face
(`grey_resb_regrid_test`, `local_coeff_regrid_test`); their tests still pass. The axis
coarse ghost was already filled by `AxisParityCoarseCC` (#309). The regrid path
(`RefineCC` of `bphi`) reads only face-adjacent coarse cells and is not changed here. The
other parabolic operators (conduction, grey and multigroup FLD) have the same stale
coarse ghosts at physical faces (#396).

## Addendum 8 (#413): coarse ghosts of the per-cell coefficient fields (SMR/AMR)

The per-cell coefficient fields `fld_chi_cell` (#204), `mgfld_chi_cell` (#217) and the resb
`eta` (#207) are filled pointwise from u0 on every cell, ghosts included, and then exchanged
with `SyncParabolicGhosts` (#279). On a multilevel mesh that exchange prolongs the fine ghosts
next to a coarser neighbour, and the min-mod slope reads the coarse ghost across a physical
face, which no neighbour sends: it held zero or a stale value (the #371/#396 class). #396 gave
the explicit operators the coarse copy of their zero-gradient fill; a coefficient field has no
such copy rule, so its coarse rule is chosen here.

Decision: the coarse ghost across a physical face is the restriction (cell average, the
2^d mean; r-volume-weighted in the (r,z) mode) of the fine physical ghosts it covers
(`MeshBoundaryValuesCC::RestrictPhysicalGhostsCC`, installed as `coarse_physical_bcs` for the
three fields). Reasons:
1. Every other cell of the coarse scratch already holds the cell average of the fine
   coefficient: the active cells (`RestrictCC`) and the ghosts next to a same-level neighbour
   (`FillCoarseInBndryCC`). The min-mod slope differences the physical ghost with those cells,
   so it must be the same quantity.
2. The fine physical ghosts are the coefficient of the physical ghost state (the closure at
   u0's boundary ghosts). Their average is the coarse-level value of that same boundary
   state; nothing new is invented, and in Cartesian coordinates a coefficient linear in space
   is reproduced exactly at the coarse centre, so the prolonged fine ghosts next to the face
   are exact for it (in the (r,z) mode the volume-weighted mean is f at the centroid; the
   weights use |r| so that a ghost across r = 0 takes its mirror cell's volume).
3. Recomputing the coefficient pointwise from a coarse ghost STATE was the alternative. It
   needs a coarse u0 at physical faces, which does not exist (`HydroBCs` fills only u0;
   `RestrictCC` restricts only active cells), and chi(average u) differs from the average of
   chi(u) for the nonlinear closures (table opacities, Spitzer eta), so it would be
   inconsistent with point 1. Zero-gradient (the #396 rule) clips the slope to 0 next to the
   face, which is wrong for a coefficient that the fine level gives a gradient there.
Only the ghosts within ng/2 coarse cells of the active range (those the fine ghosts cover,
which include every one the prolongation reads) are set. The fine physical ghosts are never
written by the exchange, so the hook sees exactly the refreshed values. Those values are
only as current as u0's ghosts: at a corner where a physical face meets a coarse/fine face,
u0's physical BC fill ran before u0's own prolongation in the task list, so that u0 corner
ghost was one stage old (#428; fixed with #409, which refills the fine physical ghosts
after the prolongation);
the coefficient rule here does not depend on it. Uniform grids do not
run the hook and are byte-identical; multilevel runs change only where the prolongation read
the stale ghost. Test: `test_unit_coeff_coarse_bc_cpu.py` / `_mpicpu.py`.
