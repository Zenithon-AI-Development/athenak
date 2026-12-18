# Single Strang-split RKL2 super-step over a composite parabolic operator

**Context.** ADR-0001 chose operator-split RKL2 super-time-stepping behind the pluggable
`ParabolicIntegrator`/`ParabolicOperator` interface, but deliberately left two questions
open: (1) when several stiff spatial operators are active (anisotropic Braginskii e/i
conduction, resistive `B_φ` diffusion, multi-group FLD radiation), do we run *one* STS
super-step over their sum or *one sweep per operator*, and (2) Lie (1st-order) vs Strang
(2nd-order) splitting between the parabolic block and the explicit hyperbolic MHD update.
The integration epic must settle both before wiring the operators into the production MHD
timestep. The per-cell point-implicit matter–radiation / electron–ion coupling is a
separate, point-stiff (zero-stencil) solve and is *not* a `ParabolicOperator`.

**Decision.**
- **Composite operator, one super-step.** A `CompositeParabolicOperator : ParabolicOperator`
  sums the sub-operators' actions, `M(u) = Σ_i M_i(u)`, returns `min_i ExplicitStableDt_i`
  (so the RKL2 stage count is set by the single stiffest term), and runs as **one** RKL2
  super-step with **one ghost exchange per substage shared across all physics**. This is
  correct because every operator already obeys the frozen-background rule (writes 0 into
  components it does not evolve); operators that touch the *same* component (isotropic +
  anisotropic conduction → energy) must **accumulate**, not overwrite.
- **Strang-wrap the parabolic block** around the hyperbolic update
  (`½·STS · hydro · ½·STS`) for global 2nd-order accuracy. The point-implicit coupling is
  Strang-wrapped *outside* the STS block (it needs no halos; do not inflate it by the STS
  substage count `s`).
- **Keep RKL2** (not RKL1/RKC) and **keep the deferred implicit backend** behind the same
  interface as the documented stagnation fallback (see Known consequence).

**Why.** This is the proven design in every production FV code that uses STS — Athena++,
AthenaPK (the Kokkos/Parthenon descendant closest to AthenaK), PLUTO (Vaidya 2017), and
MHDSTS (Nóbrega-Siverio 2018) all sum the parabolic operators into one super-step with `s`
from the minimum diffusive `dt`. RKL2's stability polynomial only needs to bound the
largest eigenvalue of the *summed* operator, which `dt_diff = min` guarantees, so summing
carries no stability penalty. Summing also dissolves the finicky Lie/Strang ordering
*among* the parabolic terms (they are added, never sequenced). **Strang is nearly free:**
because `s ∝ √(dt/dt_par)`, two half-super-steps of `s/√2` stages each total the same
substage count as one full super-step of `s` stages — the "2×" is two boundary/startup
cycles, not 2× the flux work — so we get 2nd order without paying for it, which matters
because MagLIF's strong stagnation/MRT gradients make 1st-order Lie splitting error
pollute the energetics. RKL2 over RKC because RKC needs a hand-tuned damping parameter
(`ν≈0.25/N²`) that is easy to destabilize; RKL2 has none and is monotonicity-preserving
and robust with saturated conduction (Vaidya 2017).

**Performance follow-ons (tuning, not architecture).** Fuse the summed RHS into one kernel
per substage (read the shared halo once); async-overlap the per-substage halo with interior
compute and exchange only the parabolic variables. Cap `s` and subcycle the stiffest
operator when `dt_hyp/dt_par` blows up (cf. Athena++ `sts_max_dt_ratio ~100`). The
optically-thin FLD free-streaming term saturates at `|F|→cE`, a c-CFL term STS cannot
accelerate (`dt≲Δx/c`); handle it — *only if measurement on a representative-difficult case
shows it sets the global step* — with a **local reduced-c in flux-limiter-saturated cells**
(ADR-0001's stated mitigation), NOT a global reduced-speed-of-light, which would distort the
thick-interior equilibration timescale. Do not build reduced-c preemptively.

**Known consequence — the stagnation fallback.** The validation anchor itself (FLASH,
Ellison et al. 2025, arXiv:2504.10760) does **not** use STS — it solves all diffusion fully
implicitly (HYPRE backward-Euler). The reason is the regime where STS is least trustworthy:
RKL's monotonicity guarantee is proven only for *linear, constant-coefficient* diffusion,
whereas Spitzer `κ∝T^{5/2}` is strongly solution-dependent, and Vaidya 2017 shows the
nonlinear Sharma-Hammett transverse limiter leaks *excess cross-field heat as `s` grows* —
catastrophic for MagLIF, whose entire premise is suppressing cross-field conduction. The
named trigger to enable the implicit backend (which this composite design keeps intact — the
backend integrates the same `CompositeParabolicOperator`): cross-field leakage growing with
`s`, or `s` capping out, in the dense stagnation zones. Apply Sharma-Hammett only as a
floor-triggered safety and instrument cross-field leakage vs `s`.

**Wiring decision (#115/[B2] — field strategy and Strang nesting).** ADR-0009 above
assumes the sub-operators share one field so their actions can literally be summed. In
AthenaK the wired operators act on *different* storage today — grey/multigroup FLD on the
standalone `erad`/`erad_mg`, anisotropic Braginskii conduction on the live conserved `u0`
(IEN), resistive `B_φ` on the standalone `bphi` — so #115 settles the field strategy as
**one `CompositeParabolicOperator` per evolved field**: operators that share a field sum
into a single super-step (the ADR's isotropic+anisotropic-conduction → energy case), and
distinct fields get distinct composites (a per-field super-step needs its own
per-substage exchange anyway, since the field arrays differ in shape and halo). Each
per-field composite still owns the **global min-dt `MPI_Allreduce`** behind its stable-dt
query, so every rank derives the same RKL2 stage count for that field — which is what makes
the synchronous `SyncParabolicGhosts` exchange MPI-safe even for a spatially-varying
diffusivity (it retires the per-operator deadlock workaround of #113). The Strang nesting is
**symmetric with the point-implicit coupling outermost**:
`½·coupling · ½·STS · hydro · ½·STS · ½·coupling` — realized as
(`½·coupling` → `½·STS`) in the driver's `before_timeintegrator` slot and
(`½·STS` → `½·coupling`) in `after_timeintegrator`. The coupling is therefore applied
**exactly twice per step (each over dt/2), never inside the RKL2 substage loop**, so it is
not inflated by the substage count `s`. Gated on `<mhd> strang_split` (default off → the
individual full-step operator tasks of #110–#113 run unchanged, byte-identical).

**Considered and rejected.**
- **Separate STS sweep per operator** — N× ghost exchanges per step plus a Lie splitting
  error *between* operators; the literature unanimously avoids it.
- **Lie split around the hyperbolic update** — 1st-order; the splitting error at MagLIF
  stagnation looks like a physics bug in the energetics, and Strang costs almost nothing
  here.
- **Global reduced-speed-of-light up front** — distorts equilibration in the optically-thick
  interior; the local saturated-cell cap is surgical and conditional on measurement.
- **RKC / RKL1** — RKC's damping parameter is fragile; RKL1 is only 1st-order.

## Addendum (#287): measured temporal order of the split stack

The Strang composition `(1/2 B) A (1/2 B)` is second order when every sub-step is solved
to at least second order (Strang 1968, SIAM J. Numer. Anal. 5, 506; Hairer, Lubich &
Wanner 2006, Geometric Numerical Integration, sec. II.5; McLachlan & Quispel 2002, Acta
Numerica 11, 341). A first-order sub-solver caps the composition at first order (two
backward-Euler half steps leave a local error O(dt^2)), and stiff sub-problems can reduce
the order further (Sportisse 2000, JCP 161, 140).

What the stack uses today:

| sub-step | solver | order |
|---|---|---|
| hydro / MHD | RK2 (Heun) | 2 |
| parabolic super-steps (FLD, MG FLD, conduction, resb) | RKL2 (Meyer, Balsara & Aslam 2014) | 2 |
| grey matter-radiation coupling (`mrad_coupling`, #23/#233) | point-implicit backward Euler, dt/2 twice | 1 |
| multigroup coupling (`mgfld_coupling`, #230) | backward Euler, dt/2 twice | 1 |
| electron-ion exchange (`eiq_coupling`) | backward Euler, dt/2 twice | 1 |
| HED sources (`HEDSourceStep`, #235) | once per step after the before-half (Lie) | 1 |

`test_verify_strang_order_cpu.py` measures the order at a fixed grid with dt halved
three times against a run at dt/8 of the smallest (temporal error only):

- hydro + coupled resb (`resb_couple_b0`), Strang: observed order 2.0 (1.92-2.02 over
  dens, v_r, e, B_phi and the three halvings); Lie (`strang_split = false`) on the same
  problem: 1.0-1.1. So the split itself is second order and the test can tell the two
  apart.
- hydro + grey FLD + backward-Euler coupling, Strang: first order (0.93, 1.00, 1.07 as
  dt halves from cfl 0.1). From cfl 0.4 the observed order is 0.55 although the coupling
  is not stiff there (c chi_a dt/2 ~ 0.04); explained in the #397 addendum below
  (a pre-asymptotic cancellation; 0.74 with the committed method).

Measured: hydro + resb (constant eta, no heat deposit, 1-D, uniform grid) is second
order; hydro + grey FLD + grey coupling is first order. Not measured: nonlinear
conduction, resb with local eta or Ohmic heat deposit, AMR, and the maximum-principle
step halving of the guarded super-step (#255), which is not smooth in dt. The eiq and
multigroup coupling rows and the HED source row are first order by construction (backward
Euler / Lie), not by measurement. So with any coupling task or HED source on (the MagLIF
decks) the stack is first order in time; without them it is second order where measured. Making it
second order needs a second-order coupling solver (for example trapezoidal / TR-BDF2
half steps) and a symmetric placement of the HED sources; done as the opt-in
`strang_order = 2` in #397 (addendum below; the table above is the default,
strang_order = 1). The gates are the midpoint 1.5 between the two possible orders.

## Addendum (#397): second-order coupling sub-steps and symmetric HED sources

Opt-in `<mhd> strang_order = 2` (default 1: the table above, byte-identical) makes the
Strang chain's own sub-steps second order:

| sub-step | strang_order = 1 | strang_order = 2 |
|---|---|---|
| grey coupling (`MatterRadCouplingHalf`) | BE, dt/2 twice | TR-BDF2, dt/2 twice |
| multigroup coupling (`MatterRadCouplingMGHalf`) | BE | TR-BDF2 |
| e-i exchange (`EIEquilibrationHalf`) | linearised BE | TR-BDF2 (Newton-converged BE stages) |
| HED sources (`HEDSourceStep`) | [t, t+dt] before the hydro (Lie) | [t, t+dt/2] before, [t+dt/2, t+dt] after (symmetric) |

**Method (utils/trbdf2.hpp).** TR-BDF2 (Bank et al. 1985, IEEE Trans. Electron Devices
32, 1992; Hosea & Shampine 1996, Appl. Numer. Math. 20, 21), gamma = 2 - sqrt 2, is
second order, L-stable, and needs only backward-Euler stage solves, so the existing
nonlinear, table-correct, energy-conserving BE kernels are reused. Crank-Nicolson was
rejected: it is A-stable but not L-stable (R(-inf) = -1), so a stiff exchange
(c chi_a dt ~ 1e3 in the liner) flips sign every step instead of relaxing (Hairer & Wanner
1996, Solving ODEs II, sec. IV.3). The TR stage is realised as the implicit midpoint rule
(a BE solve over gamma h/2 and a linear extrapolation); it has the trapezoidal rule's
linear stability function and order. Each stage conserves the exchange total, and
A + B = 1, so energy is conserved to round-off as before. State-dependent coefficients
are taken at the stage solution, not frozen at the stage start (a first-order error):
the per-cell grey opacity and the e-i rate K(T_e, T_i, Zbar) with its heat capacities by
a bracketed root solve of the BE balance (Illinois method, Dowell & Jarratt 1971; the
e-i solve tries Newton first), whose bracket [0, full relaxation] follows from the
monotone BE exchange; the 1T EOS-aware c_v by Picard. Tolerance 1e-11 relative (10x the
table's own temperature-inversion tolerance), at most 60 iterations. No linear method of
order > 1 preserves positivity for every step (Bolley & Crouzeix 1978): if a stage state
or the result has an energy <= 0 (or below the table floor rho e(rho, T_min) on the
tabulated paths), a stage solve does not converge, or (e-i) the result crosses
T_e = T_i (for linear exchange whenever z = tau K (1/C_e + 1/C_i) > 1 + sqrt 2, where
R(z) < 0), the cell takes the first-order BE step for that half step. So the e-i step is
first order where z > 2.4; the grey and multigroup steps keep TR-BDF2 there (overshoot
bounded by min R = -0.21). The fallback is not counted in the output; an instrumented
build showed none in the order legs below, also with a 50x radiation-matter contrast.

**Measured** (`test_verify_strang_order_cpu.py`, control run at dt/8, gate 1.5):

- hydro + grey FLD + grey coupling (strang_coupling bump): strang_order = 1 p = 0.93-1.08
  (cfl 0.1-0.0125); strang_order = 2 p = 1.69-1.99 (cfl 0.4-0.05).
- hydro + coupled resb + preheat (cyl_zpinch, q over the whole run): Lie placement
  p = 1.03-1.11; symmetric p = 1.96-2.06.
- e-i exchange through the driver (uniform box): ideal EOS, Spitzer K: BE 1.02-1.10,
  TR-BDF2 1.99-2.02; tabulated_3t Al, Lee-More: BE 1.01-1.10, TR-BDF2 1.99-2.02.
- multigroup coupling (uniform box): ideal arrowhead BE 1.05-1.10, TR-BDF2 2.00-2.07;
  tabulated electrons BE 1.01-1.10, TR-BDF2 1.99-2.04.
- grey coupling alone, tabulated + opacity-local (coupling_order_test): B1 electron path
  TR-BDF2 1.88-1.99; 1T EOS-aware path BE 0.99-1.09, TR-BDF2 2.01-2.02. One step at
  c chi_a dt/2 = 1e6: the radiation reaches equilibrium with T_e (gap 3e-6 of the initial
  gap; Crank-Nicolson would keep |R| -> 1), positive, conserved, and different from the
  BE step (the TR-BDF2 step was taken). With a strong contrast (E_r = 12-50 a T_e^4, the
  matter energy moves 1.2-1.5x) the measured orders on this tabulated path are erratic
  for both methods (BE 0.84-1.35, TR-BDF2 1.08-3.4; the table data are only piecewise
  smooth), with TR-BDF2 errors 20-50x below BE; this is not used as a gate.

**The 0.55 at cfl 0.4 (#287).** Not reproduced on main or on the #399 merge commit with
the committed method (0.74 for the (0.4, 0.2) pair). The sub-1 reading is a
pre-asymptotic cancellation: the strang_order = 1 error is e1 = a dt - b dt^2 with the
two terms anti-aligned (per-cell cosine -0.97 to -0.996 between e1 - e2 and the
strang_order = 2 error e2; |e1 - e2|/dt and |e2|/dt^2 constant to 5% from cfl 0.4 to
0.025). With r = b/a = 0.68 this gives p(0.4, 0.2) = log2(2(1 - 0.4 r)/(1 - 0.2 r)) = 0.75.
It is not stiffness (c chi_a dt/2 = 0.04) and not RKL2 stage-count changes or the #255
guard: the TR-BDF2 stack is second order (1.93) from the same cfl.

**Still first order with strang_order = 2.** The burn and alpha sources keep their
frozen-T_i / frozen-tau sub-solvers inside each half (first order in their own
temperature feedback; follow-up #429). Only time-and-position sources (the preheat)
are second order by the symmetric split alone; the burn tally `ndot` is then the rate of
the second (post-hydro) half call. The e-i step in its stiff range (above). Not measured:
stiff order reduction (Sportisse 2000; every order leg has c chi dt/2 < 0.1), AMR, MPI
decomposition of the order study (the kernels are per cell), the #255 halving (not
smooth in dt).

**Why opt-in.** The default changes the answer of every Strang deck with a coupling or HED
source (the snapshot baselines `maglif_*` and the B1 decks), so it is a deck decision.
The faithful decks should set `strang_order = 2` with their next baseline capture;
a deck with `<burn>` or `<alpha>` stays first order in those sources.

**Effect on B1** (reduced GPU B1 of `test_verify_maglif_b1_operators_gpu.py`, 72x4x32,
to 80 ns, strang_split = true, decks unchanged): mean relative |order 2 - order 1| at
80 ns with the deck's e-i exchange only: e_ele 0.74%, v_z 0.17%, v_r 0.07%, B_phi 0.04%,
rho 0.01%; with grey FLD + coupling on as well: e_ele 0.39%, v_z 0.16%, B_phi 0.03%,
rho 0.01%. Same step count. Cost on an A100: 2.3x the wall time with the e-i exchange
alone (61 s -> 141 s: the converged e-i stage solves invert the table several times per
cell), 1.3x with FLD + coupling (226 s -> 296 s).
