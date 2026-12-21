# Radiation/diffusion advanced by operator-split super-time-stepping, behind a pluggable parabolic-integrator interface

**Context.** The MagLIF/Z-pinch target needs multi-group flux-limited radiation diffusion (FLD),
flux-limited electron/ion thermal conduction, and Spitzer resistivity, at 5 µm / 200 ns on a single
A100 (scaling to a few). These are stiff parabolic operators; naive explicit integration collapses the
timestep (`dt ~ Δx²/D`). AthenaK has **no** implicit/elliptic solver infrastructure (no multigrid, CG,
HYPRE/PETSc/AMGX); building one is a large, GPU-scaling-sensitive effort. FLASH/CASTRO/RAMSES solve
multigroup FLD fully implicitly; RKL2 super-time-stepping (Meyer, Balsara & Aslam 2014) is a proven
explicit alternative for parabolic terms — including, in that paper, grey flux-limited radiation
diffusion — and scales far better in parallel (Vaidya 2017; Caplan 2017 found RKL competitive with or
better than implicit PCG, with some accuracy limitations).

**Decision.** Advance all stiff diffusion via **operator splitting**, in AthenaK's existing
`before/after_timeintegrator` tasklist slots (once per hydro step, wrapping the RK `stagen` loop):
- **Spatial diffusion** (FLD groups, e/i conduction, resistive B): a **`ParabolicIntegrator`** strategy
  selected at runtime (`<time> parabolic_integrator = sts | implicit`). `sts` = RKL2; `implicit` is a
  deferred matrix-free Krylov/multigrid (or AMGX) backend. Both call the *same* `ParabolicOperator`
  action (flux-divergence), shaped like the existing `Conduction::AddHeatFlux` /
  `Resistivity::OhmicEnergyFlux`. No physics kernel is rewritten when the backend is swapped.
- **Local matter–radiation & electron–ion exchange** (point-stiff, not spatial): a per-cell
  **point-implicit** solve (arrowhead system, groups couple only through electron temperature →
  O(N_group) Schur elimination + Newton), reusing the `RadFluidCoupling` / `ion-neutral` IMEX pattern.

We ship **STS first** (it also serves conduction/resistivity, which need it regardless) and do **not**
build the implicit backend until a real problem demonstrates STS cannot scale.

**Why (the hedge).** Fully explicit STS maximizes GPU scaling and avoids a large solver build; the
operator/integrator split means choosing STS is *not* a strong bet — the implicit backend can drop in
behind the same interface later. This matches the stated preference: explicit ideally, implicit only if
accuracy/scaling later demands it.

**Known consequence (thin-region c-CFL).** In optically-thin cells the flux limiter makes FLD
free-stream at `c` — a hyperbolic term STS cannot accelerate (`dt ≲ Δx/c`). Mitigation: cap the
radiation transport speed (local reduced-c) in flux-limiter-saturated cells, accepting reduced
thin-region radiation fidelity (acceptable for ICF, where energy lives in the dense liner/fuel). If this
proves unacceptable on real problems, that is the trigger to enable the implicit backend.

**Considered and rejected (for now).** (a) Implicit FLD up front — most robust, but large build and not
needed to start. (b) Multigroup M1 + reduced-speed-of-light — reuses in-tree M1 but distorts
radiation–matter equilibration and costs 4× radiation memory.

**Update — AMR reinforces this.** AthenaK's native block-AMR is in scope (5 µm is the finest level, not
uniform). Explicit STS is AMR-*local* (same prolongation/restriction as the hyperbolic update), whereas
a fully-implicit FLD on AMR would require a multilevel linear solver — a further argument for STS-first
and against premature implicit.

---

## Addendum (issue [A2]/#109) — per-operator STS-vs-flux-fuse routing decision

**Why this addendum.** ADR-0001 above advances *stiff* spatial diffusion by operator-split STS, but not
every parabolic operator is stiff enough to earn the per-substage multi-block ghost exchange that STS
costs (the `SyncParabolicGhosts` helper, #108). The alternative is the **flux-fused** path: the diffusive
flux rides the hyperbolic flux update and the global timestep simply becomes `min(dt_hyp, dt_exp)` (see
`Hydro::NewTimeStep`, `src/hydro/hydro_newdt.cpp`, the `cond_operator_split == false` branch). Flux-fusion
adds **no** per-substage exchange and inherits AthenaK's hyperbolic scaling for free, but if `dt_exp <
dt_hyp` it slows the *whole* simulation by the stiffness ratio `r = dt_hyp/dt_exp`. STS instead covers the
hyperbolic step in `s ≈ ceil((sqrt(9+16 r)−1)/2)` substages (Meyer, Balsara & Aslam 2014), i.e. cost
`~sqrt(r)` rather than `~r`. So the trade is: **flux-fuse a mild operator** (`r ≲ 1`, dt_exp does not
bind — free); **super-time-step a stiff one** (`r ≫ 1`, sqrt(r) ≪ r). The pragmatic cutoff is
`FLUX_FUSE_RATIO = 2.0` (flux-fuse only operators whose explicit dt is within ~2× of the hyperbolic dt);
it is a tunable constant in the diagnostic, not a hard physical boundary.

**The diagnostic.** `tst/test_suite/verification/stiffness_diagnostic.py` reports, per operator,
`dt_exp` (mirroring each operator's C++ `ExplicitStableDt` closed form) relative to `dt_hyp` (the
hyperbolic CFL limit) on a **representative-difficult** MagLIF stagnation config — 5 µm resolution, hot
(~2 keV) DD fuel, cold (~10 eV) Al liner edge, optically-thick and optically-thin radiation — built from
standard Spitzer/Braginskii transport closed forms (NRL Plasma Formulary). It also reports the resulting
RKL2 stage count and the routing label. It is unit-tested against hand-computed known ratios on a
controlled dimensionless config (`test_verify_stiffness_diagnostic_cpu.py`). The measured ratios on the
difficult config (engineering estimates, robust to O(1) constant uncertainty):

| Operator | dt_exp/dt_hyp ratio `r` | RKL2 stages `~sqrt(r)` | Decision |
|----------|-------------------------|------------------------|----------|
| Electron/ion thermal conduction (iso + Braginskii aniso, κ∥) | ~3·10³ | ~110 | **STS** |
| Resistive B (Spitzer η, cold-liner / vacuum floor) | ~2·10³ | ~90 | **STS** |
| Multigroup FLD radiation — optically-thick (diffusive) | ~9·10³ | ~190 | **STS** |
| Multigroup FLD radiation — optically-thin (free-streaming) | ~1·10⁴ | ~230 | **STS** *(see caveat)* |

**Decision.** All three stiff HED operators — thermal conduction, resistive B, and multigroup FLD
radiation — route to **STS**. None is remotely mild on the difficult config (every `r` ≫ the
FLUX_FUSE_RATIO cutoff by 3+ orders of magnitude), which is exactly the stiffness ADR-0001 chose STS to
absorb; flux-fusing any of them would collapse the global timestep by ~10³–10⁴×. The flux-fused path is
retained as the documented home for any operator that *is* mild (e.g. ordinary isotropic viscosity, which
is out of the MagLIF stack), and such operators add no per-substage exchange by construction.

**Caveat — thin-cell radiation (restates ADR-0001's "known consequence").** The optically-thin radiation
"stiffness" is **not** diffusive: the Larsen limiter free-streams at `c`, so `dt_exp` collapses to the
`c`-CFL floor `dt ~ dx/c`, and STS **cannot** accelerate a hyperbolic light-speed term (the large stage
count there is the symptom, not a win). The mitigation is the **local reduced transport speed** in
flux-limiter-saturated cells — built *only if* measurement on a real run shows it sets the global
timestep (ADR-0001) — **not** flux-fusion (which would slow everything else equally) and **not** a global
reduced speed of light (which distorts thick-interior equilibration). This keeps "absence of a thin-cell
mitigation" a falsifiable, measured decision rather than a silent assumption.

**Amendment (#230): the multigroup coupling runs in the driver.** The per-cell arrowhead coupling
used to be called only by a verification pgen, so the driver ran the multigroup FLD operator
transport-only. It now runs as the Strang-branch task `MatterRadCouplingMGHalf`. It is gated by
`<mhd> mgfld_coupling` (default off, needs `mgfld_operator_split` and `strang_split`) and wraps the
super-step as half steps next to the grey coupling (`cpl → cplmg → sts … sts → cplmg → cpl`).
- **Matter target:** the gas internal energy `E − KE − ME` (KE and ME from the face-averaged field),
  or with `mgfld_ele_energy` the electrons (`e_ele` and `E`, `e_ion` untouched).
- **Closure:** ideal `e = mgfld_cv T` through the arrowhead solve. The e-i term is left out because
  #234 owns that exchange. With `mgfld_eos_aware` (tabulated_3t, electrons only), the balance is
  solved on the table's own `ρ e_e(ρ,T)` with no linearisation (`MultigroupElectronExchangeTable`),
  like the grey #233 solve. At a table edge, all groups share the capped exchange through one scale
  factor, so every `E_g` stays ≥ 0.
- **Opacity:** the per-group Planck extinction `χ_P,g = ρ_bg κ_P,g(ρ_bg, T_bg)` is frozen at the
  operator's background, like its transport `χ_g`. Per-cell `χ_g` is #217, so this fidelity limit
  stays visible. The Planck absorption mean is used for both emission and absorption (LTE, Kirchhoff),
  as in the arrowhead verification pgen; the table's separate emission mean is not used.
- **Units:** as for the transport `χ_g`, `ρ_bg`, `T_bg` are in table units (g/cc, eV) and `ρ_bg κ` (1/cm)
  is used as 1/code length with no `<units>` conversion (the grey path converts through
  `OpacityCodeFromCgs`). `mgfld_arad`, `mgfld_kboltz` (and `mgfld_cv` on the ideal path) must be set in
  the deck; they are not derived from `<units>`. A dimensional deck must make these consistent itself.
  Unit conversion for the multigroup operator goes with #217 and #287.
- **Limits:** grey and multigroup coupling cannot both be on (each would draw the same matter energy).
  The gas target uses the constant `mgfld_cv` (no tabulated `ρ(c_v,e + c_v,i)` as in the grey path);
  tabulated runs must target the electrons. The groups are closed at the table's outer bounds, so the
  equilibrium spectrum is `Σ_g B_g ≤ aT⁴`. Tables with more than `kMaxCoupledGroups` (64) groups are
  rejected.

## Addendum (#255, 2026-12-17): maximum-principle guard for nonlinear operators

**Problem.** At the committed super-step (`dt_super = 0.5`) the 4096-cell LF-on multigroup Marshak
front overshot to `E_g2 ≈ 84`. The study showed:
- It is not the LF limiter: the characteristic-speed LF (`α = c (λR)^{n+1}`) only lowers the
  overshoot (84 → 19); LF off runs away.
- It is not the linear stability polynomial: the Jacobian of the operator at the start of a failing
  step has a real spectrum inside the RKL2 interval, and `|R_s| ≤ 1` there for s = 386.
- It is the nonlinear operator at large stage counts. RKL2 theory (Meyer, Balsara & Aslam 2014) is
  for a linear operator; the flux limiter is re-evaluated at every internal stage. At 4096 cells every
  run with s ≥ 244 failed (stage margins 0.07–0.55 %), every run with s ≤ 216 passed; adding stages
  (2.6 % margin at s = 396) or freezing the limiter over the step removes the overshoot, but freezing
  moves the front (the limiter must follow the solution).
- Good steps keep the discrete maximum principle to round-off (worst 1.5e-13); failing steps break it
  by 25–100 %.

**Decision.** An operator whose exact solution obeys a maximum principle declares it
(`ParabolicOperator::MaximumPrincipleBounds`, default: none). `OperatorSplitStep` then checks each
super-step: the result must stay inside the rank-global pre-step bounds, widened by the operator's
boundary values, to `s² ε`. That tolerance is a round-off allowance: the internal round-off of an
s-stage three-term recursion grows at most like s² (Verwer, Hundsdorfer & Sommeijer 1990, Numer.
Math. 57, 157). Accepted steps sit at 1e-21 to 1e-13 relative and rejected ones at 1e-2 to 0.4, so
the result does not depend on the exact value. A violating or non-finite step is undone before the
projection and redone as two half steps, recursively. At most 10 levels: at the deepest level a bound
violation is accepted with a warning counted at powers of 2, and a non-finite field is fatal. The
bound reductions map NaN/inf to ∓∞, because Min/Max reducers skip NaN. `FLDMultigroupOperator` (per group) and `FLDGreyOperator`
declare bounds (FLD is a diffusion equation with `D = cλ/χ ≥ 0`; the Dirichlet source widens the
bounds). Operators that declare nothing (conduction, anisotropic conduction, resistive B, alpha
diffusion) are unchanged byte for byte; a declaring operator's steps that keep the bounds are
unchanged too.

**Evidence.** 4096 cells, `n_super` = 40/100/160: `E_g2` window max 0.729/0.726/0.727 (the
`n_super = 320` reference is 0.737; before: 84/1.23/0.73). The LF-on legs at 1024 and 2048 cells are
unchanged. The LF-off legs at 1024 and 2048 (n_super = 320) each reject their first step; the
1024-cell rejection is at s = 68 with a 6 % undershoot, so the failure is not confined to s ≳ 250. The
measured LF-on/LF-off deltas are unchanged to 3 digits.
`test_verify_multigroup_lf_convergence_cpu` checks the committed super-step at 4096 cells against the
analytic Planck lock (deviation 9.4e-5 against the 5e-3 tolerance) and for convergence toward the
`n_super = 320` leg (window L1 3.7e-2 at n_super = 40, 2.8e-2 at 80). With the guard the bare
centered (LF-off) 4096-cell leg is also healthy (Planck-lock deviation 9.5e-5); before, it ran away.
So the #221 reading that the bare centered scheme has no continuum limit was confounded by this RKL2
failure. Whether the LF term is still needed is re-assessed in #344. `n_super = 320` is not
dt-converged on this deck (see #256), so the n_super = 40/80 check is health plus ordering only.

**Limits.** The guard costs one field copy and two bound reductions per super-step, plus the redone
steps when it fires. Isotropic conduction and alpha diffusion also obey a maximum principle but are not
switched on here (their committed legs have not shown the failure); anisotropic conduction does not
obey one in this discretisation. The halving keeps the operator-split coupling cadence, so the
splitting error is unchanged.

## Addendum (#330, 2026-12-18): implicit (backward-Euler) grey FLD backend

**Trigger.** The ADR names the trigger for the implicit backend: a real problem on which STS cannot
scale. Radiation-on MagLIF B1 is that problem (#330). At 3.125 um the explicit FLD limit is set by
flat, optically thin cells (vacuum now, hot fuel at stagnation), where `D = c/(3 chi)` is large; RKL2
needs about 4,000 stages per half step, and the stage count grows like `sqrt(c dt/(chi dx^2))` in any
explicit scheme. A raised opacity floor was measured and rejected for the stagnation phase (#330).
The owner approved the implicit backend on 2026-12-18.

**Scope.** Grey FLD only (`FLDGreyOperator`, field `erad`), opt in with `<mhd> fld_implicit = true`
(default false: no new task, byte-identical). Multigroup FLD, conduction and resistive B keep RKL2;
the multigroup port is a follow-up issue. The backend sits behind the existing `ParabolicOperator`
contract: an operator that supports it supplies its lagged face conductances
(`ParabolicOperator::ImplicitLinearisation`); the solver is physics-agnostic.

**Discretisation (same as the explicit operator).** The face flux of the explicit operator is
`F_f = -D_f (E_R - E_L)/w_f - (1/2) u alpha_f (E_R - E_L) = -K_f (E_R - E_L)`, with
`D_f = c lambda(R_f)/chi_f`, the Larsen limiter `lambda`, the harmonic face `chi_f` (#204), the gated
Lax-Friedrichs speed `alpha_f` (#194) and the face width `w_f` (`dx1`, `x1v dx2`, `dx3`). The
implicit step keeps exactly this `K_f >= 0`. Lagged once, from the state at the start of the step,
it is the linearly implicit step of Turner & Stone 2001 (ApJS 135, 95) and Howell & Greenough 2003
(JCP 184, 53); those codes run near the hydro time step. At `dt >> dx/c` one lagged linearisation
is not enough: in a flat cold region the frozen `K` is the thick value `c/(3 chi)` (`R = 0`), and
one step carries energy far ahead of the light front. Measured on the Dirichlet front test
(`test_unit_fld_implicit_cpu.py` (g), 256 cells, `t = 0.05`): at `dt/dt_exp` = 33682, 16841,
8421 the L1 distance to an RKL2 reference is 5.6e-2, 3.6e-2, 2.2e-2 with one lagged
linearisation and 1.56e-2, 8.8e-3, 4.8e-3 with the limiter iterated to convergence. So the
solver can iterate the linearisation (Picard: re-evaluate `K_f` from the latest iterate and
solve again) until `max|x_p - x_{p-1}| <= picard_tol S`, fatal if `npicard` passes do not reach
it. Picard converges linearly here (43-55 passes for `picard_tol = 1e-6`); if B1 needs many
more, a Newton-Krylov step on the same matrix-free operator is the follow-up. Stage 1 exposes `npicard`/`picard_tol` to the solver's caller and tests
both modes; the wired option (stage 4) will default to converged Picard, with the pass counts
measured on B1 recorded here.

**Time discretisation.** Backward Euler on `E` alone:
`V_i (E_i^{n+1} - E_i^n)/dt = -sum_f A_f F_f(E^{n+1})`. It is first order and L-stable. With
`K_f >= 0` the matrix is a symmetric, strictly diagonally dominant M-matrix, so for every `dt` the
EXACT solution of the linear system keeps `E >= 0` and the discrete maximum principle (no new
extrema; bounds widened only by the Dirichlet value) (Varga 1962, Matrix Iterative Analysis, ch. 3;
Berman & Plemmons 1994, ch. 6). The committed field differs from it by at most `2 tol S` per step
(see Solver), so positivity and the maximum principle hold to that bound; the operator's positivity
floor stays as a backstop, and non-finite input is fatal (the role the #255 guard has on the RKL2
path). In cylindrical coordinates the matrix is symmetric to round-off (the face coefficient is
formed from the volume and the divergence), which CG tolerates. Crank-Nicolson was rejected: its amplification
factor tends to -1 for `dt >> dt_exp`, so it is not positive there. A second-order L-stable scheme
(TR-BDF2) is possible later; the stack is first order in time already whenever a coupling task is on
(ADR-0009 addendum, #287/#397).

**Matter coupling: unchanged (operator split).** The point-implicit matter-radiation exchange
(`mrad_coupling`, #23/#233) stays outside the transport step, Strang-wrapped exactly as now
(`cpl/2 . FLD/2 . hydro . FLD/2 . cpl/2`). The implicit backend replaces only the RKL2 super-step of
the `erad` composite (Strang) or the Lie FLD task. A fully coupled implicit `E`-`T_e` solve is not
built: the exchange is local and already implicit, and coupling it into the transport solve would
make the system nonlinear and nonsymmetric. The splitting error is the same as today.

**Linear system.** Multiplied by the cell volume:
`(V_i/dt) x_i + sum_f A_f K_f (x_i - x_nb(f)) = (V_i/dt) E_i^n + b_D,i`.
Each face term appears with the same coefficient `A_f K_f` in the rows of both cells, so the matrix
is symmetric; it is the weighted graph Laplacian plus the positive diagonal `V/dt`, so it is
symmetric positive definite. Cartesian: `V = dx1 dx2 dx3`, `A_1 = dx2 dx3`. Cylindrical (r,z):
`V = (1/2)(r_+^2 - r_-^2) dz`, `A_r = r_f dz`, `A_z = (1/2)(r_+^2 - r_-^2)`; the axis face has
`A = 0` (no flux through the axis). (r,phi) uses the arc width `x1v dphi` as the explicit operator
does. Inactive directions contribute a constant factor. The matrix-free product reuses the explicit
flux and `FluxDiv*` kernels: `A x = V (x/dt + FluxDiv(F(x)))`.

**Boundary conditions (those of the explicit operator).** Zero-gradient faces carry no flux and drop
out. The inner-x1 Dirichlet source (ghost `2g - E`) adds `2 A K` to the diagonal and `2 A K g` to the
right-hand side. Internal block faces and periodic faces take the neighbour's value through the
existing ghost exchange (`SyncParabolicGhosts`), once per matrix-vector product.

**Conservation.** The committed field is the flux-form update from the solver iterate `x`:
`E^{n+1} = E^n - dt FluxDiv(F(x))`, with the same face fluxes on both sides of every face. So
`sum V E` changes only by the boundary fluxes, to round-off, whatever the solver tolerance (before
the positivity floor, which the tolerance bound keeps from firing while it is below the field). It
differs from `x` by `dt r_i/V_i` (`r` the solver residual), which the stopping test bounds per cell.

**Solver.** Preconditioned conjugate gradients (Hestenes & Stiefel 1952; Saad 2003, Iterative
Methods for Sparse Linear Systems, alg. 9.1), matrix-free on Kokkos, initial guess `E^n`. Stopping
test in the scaled maximum norm: with `W = V/dt`, every row of `W^-1 A` has diagonal excess at least
1, so `||(W^-1 A)^-1||_inf <= 1` (Varah 1975, Linear Algebra Appl. 11, 3) and the error of the iterate
is at most `eta = max_i |r_i|/W_i` in every cell. CG stops when the TRUE residual (recomputed at
exit; CG restarts from `x` if the recurrence drifted) has `eta <= tol S`, with
`S = max(max|E^n|, max|g|)` over the Dirichlet data `g`. By the maximum principle `S >= |x*|`, and
unlike `max|b|/W` it does not grow with `dt` in the wall cells. The committed field is then within `2 tol S` of the exact
backward-Euler solution in every cell, and backward Euler is non-expansive in this norm, so the
bounds add over steps. A 2-norm test was rejected: in (r,z) it lets near-axis cells (volume
`~1/N_r` of the outer ones) and cold cells next to hot ones carry errors far above `tol |E|`. The
round-off adds at most about `56 eps (kappa + 1) S` per step (Higham 2002, lemma 3.1, counting the
rounding of `b`, of the residual in both the stopping test and the commit, and of the commit;
derivation in the test pgen header; the tests use `64 eps`), so `tol` must stay well above
`eps kappa` (the fatal message reports the Gershgorin `kappa`). Measured: the Dirichlet front with
`tol = 1e-10` converges at `kappa = 1.9e6` and stops at `kappa = 1.9e7`. Stage 4 chooses the policy
for B1 (an effective tolerance `max(tol, c eps kappa)`, or a shorter step) and records it here. A Picard tolerance must be at least `20 tol` (the change between passes has a
noise floor of `2 tol S`). Every `K_f` must be finite and `>= 0` (checked; a negative upwind weight
would break the M-matrix). Caller parameters in stage 1: `tol`, `maxit`, `npicard`, `picard_tol`; the
`<mhd>` names (`fld_implicit_tol`, ...) and their defaults come with the wiring in stage 4, which
also decides whether non-convergence stays fatal or falls back to RKL2 for that step. Non-finite
right-hand side, conductances or residuals are fatal. Dot products are rank-local Kokkos reductions
plus one `MPI_Allreduce`, so every rank takes the same iterations. Preconditioners:
1. Jacobi (stage 1). Iterations grow like `sqrt(kappa)`, about the RKL2 stage count: correct, but no
   speed-up by itself.
2. Geometric multigrid V-cycle (stage 2, as built in `src/driver/implicit_mg.{hpp,cpp}`; opt-in
   `precond = mg`, default `jacobi`). One V-cycle is the PCG preconditioner. It must be a fixed
   symmetric positive definite operator, so it uses `R = P^T`, the same number `nu` of damped-Jacobi
   sweeps before and after, and an exact bottom solve. It is symmetric to round-off, because a face
   shared by two blocks is stored by both from each block's own coordinates.
   - Levels: cell-centred 2:1 coarsening of every active direction inside each MeshBlock, while
     all block sizes are even.
   - Coarse operator: not Galerkin. `V/dt` is summed over the children. The face conductances and
     the Dirichlet terms are summed over the sub-faces and halved, because the face distance
     doubles. For constant coefficients this equals the rediscretised operator on Cartesian faces
     and on cylindrical r- and z-faces. On cylindrical phi-faces it is `(1/r1 + 1/r2) r_c/2` times
     the rediscretised value: 4/3 next to the axis, `1 + O(dr^2/r^2)` away from it. Without the
     factor 1/2 the coarse levels are too stiff and the iteration counts grow with resolution
     (Braess 1995, Computing 55, 379).
   - Transfers: prolongation is cell-centred bilinear (trilinear) and restriction is its transpose
     (weights 1/4, 3/4, 3/4, 1/4 per direction). At a physical wall the ghost is the reflected
     cell value, with sign -1 for Dirichlet and +1 for zero flux or the axis. The orders satisfy
     `m_P + m_R = 4 > 2`, the condition for a resolution-independent cell-centred V-cycle (Hemker
     1990, Appl. Numer. Math. 6, 125; Wesseling 1992, sec. 5.3). A first version with
     piecewise-constant `P` and `R` (`1 + 1 = 2`) still let the iterations grow, with fitted
     exponents 0.13-0.18 in `N` (tol 1e-10, N up to 256-512).
   - Smoother: damped Jacobi with `omega = 2d/(2d+1)`, the best smoothing factor for the
     `d`-dimensional Laplacian (Trottenberg, Oosterlee & Schueller 2001, sec. 2.5); `nu = 2`.
   - Halo exchange: faces, edges and corners (the tensor-product transfers read them), before
     every smoothing sweep, residual, restriction and prolongation. Same-rank neighbours are
     copied on the device; remote ones are host-staged MPI on a duplicated communicator, with
     buffers reused between calls. The V-cycle has no global reductions, so `M^-1` is bitwise the
     same on every decomposition (tested).
   - Bottom: the coarsest cells of all MeshBlocks are gathered to every rank and solved by dense
     Cholesky, refactored at every PCG solve (so at every Picard pass, since the conductances
     change). The cost is `nbot^3/3` host flops per rank and solve, plus `nbot^2` per V-cycle and
     a device-host copy. That is negligible for the few hundred blocks of the target runs, and
     about 2e10 flops at the 4096-cell cap, which is checked at construction. Gathering to one
     rank, agglomerating blocks, or a fixed-count iterative bottom are follow-ups if large meshes
     need them.
   - Limitation: iteration scaling is measured in Cartesian 2D/3D and (r,z). In (r,phi) the phi
     coupling grows like `1/r^2` near the axis, a strong anisotropy where point smoothing with full
     coarsening is weak. (r,phi) is tested for symmetry and positive definiteness only. Line
     smoothing or semi-coarsening is the remedy if an (r,phi) run needs it.
   Measured on the A100: 10 steps at fixed `dt`, so `dt/dt_exp` grows as `N^2`. Each run's tol is
   above its round-off floor `64 eps (kappa + 1)`: 1e-8 Cartesian, 1e-6 (r,z), where the
   Gershgorin `kappa` bound reaches 6.4e7 from the small cells at the axis. Total PCG iterations:
   | case | N | multigrid | Jacobi |
   |---|---|---|---|
   | 2D | 32-1024 | 53, 58, 61, 62, 61, 63 | 427 to 13047, doubling |
   | (r,z) | 32-256 | 43, 49, 55, 56 | 592 to 4466, doubling |
   | 3D | 16-128 | 50, 58, 63, 64 | — |
   At 1024^2 a run takes 2.3 s with multigrid and 7.3 s with Jacobi; on one CPU core at 512^2 it
   takes 10.3 s and 42.6 s. Each number is one run of the `fld_implicit_test` pgen built with
   CUDA: `problem/precond=mg|jacobi problem/nsteps=10 problem/t_end=1e7 problem/tol=<tol>`, with
   32^2 blocks (2D) or 16^d blocks; the sum of `total_iters` is printed by the pgen.
3. AMR/SMR (stage 3, as built in `src/driver/implicit_diffusion.cpp` and `implicit_mg.cpp`): one
   composite system over the leaf blocks, solved by a Krylov method with a composite multigrid
   preconditioner (not FAC). At every fine/coarse face the coarse cell's flux is the sum of the fine
   sub-face fluxes, in every matrix-vector product and in the commit, so `sum V E` is conserved
   across levels to round-off (the column sums of `A - W` vanish). The fine ghost next to a coarser
   block is set by `cf_interp`:
   - `quadratic` (default): the quadratic interpolant of the tangentially interpolated coarse value
     and the two fine cells on the same normal line, `g = (8/15) c + (2/3) f1 - (1/5) f2` (Martin &
     Cartwright 1996, LBNL-38800; Johansen & Colella 1998, J. Comput. Phys. 147, 60), limited (below).
     The unlimited operator is exact for linear fields in Cartesian directions and in z (in r the
     coarse values are volume averages, centred at the r-centroid, so it is exact only to
     `O(dr^2/r)`), and second-order accurate. It is not symmetric and not an M-matrix, so the step
     uses right-preconditioned BiCGStab (van der Vorst 1992).
   - `two_point`: the ghost is the coarse cell, the fine conductance is scaled to the centre
     distance `3 dx_f/2`, and the coarse `K A` is the sum of the fine `K A`. The matrix stays a
     symmetric M-matrix (PCG, maximum principle, the error bound below), but the tangential offset
     of the coarse centre makes the scheme first order: the composite mesh is then less accurate
     than the unrefined coarse mesh.
   - `quadratic_unlimited`: the quadratic closure without the limiter, kept for the tests.

   **Limiter.** The `-1/5` weight lets a steep front drive the quadratic ghost far outside its data
   (hot `f2`, cold `f1` and `c` give `g ~ -e_hot/5`), and the negative tangential weights let a hot
   coarse neighbour drain a cold coarse cell along the interface. Measured on a front with
   `e_hi/e_lo = 1e6` crossing a fine/coarse face from fine to coarse (`dt = 100 dt_exp`, 10 steps),
   the unlimited closure makes `E` negative and the positivity floor adds 2.2e-3 (2D, N = 64) and
   2.7e-6 ((r,z)) of the total energy. So a ghost takes the two-point value `(2/3) c + (1/3) f1`
   (with the unscaled `K` exactly the `two_point` flux, an M-matrix row) when its quadratic value
   lies outside `[min, max]` of the values it is built from, beyond round-off and the solver noise
   `tol S` of the tested field (the
   no-new-extremum test of Barth & Jespersen 1989, AIAA 89-0366, used here for the coarse/fine
   interpolation as limited prolongation is in Berger & Colella 1989, J. Comput. Phys. 82, 64), or
   when one of those values is negative. The marks are set on the lagged state in `Linearise`,
   checked again on the solution after each solve (ghosts only switch from quadratic to
   two-point), and the step is re-solved until none switches (cap 10 re-solves, counted). Within a
   solve the marks are fixed, so the operator is linear and conservative. Smooth data keep the
   quadratic ghost: no ghost switched in any smooth-mode run (N = 32-128).

   **What is guaranteed and what is observed.**
   - Guaranteed, every closure: conservation of `sum V E` to round-off (flux form; the floor's
     energy is recorded by the operator and closes the budget), and `E >= efloor` after the step
     (the operator's floor).
   - Guaranteed for `two_point` only: the discrete maximum principle and positivity without the
     floor, to the solver bound (M-matrix), and `||A^-1 W||_inf <= 1`.
   - Observed for `quadratic` (limited): no floor energy and `E >= 0.9999 e_lo` in all the
     crossing-front cases (2D both directions, (r,z) both directions, 3D, N = 32-128, also with
     `e_lo = 1e-12 < tol e_hi` and with three Picard passes). This is not proven: at the committed
     solution every quadratic ghost is non-negative, within its data range (to round-off and
     `tol S`) and built from non-negative values, unless the re-solve cap was reached (a warning
     is printed once and the steps are counted), but the matrix is still not an M-matrix.
   - In later Picard passes the marks only tighten, so the passes cannot alternate between mark
     sets. The marks are tested on a solver iterate, so a ghost at the threshold can switch on one
     MPI decomposition and not on another; the fields then differ by that switch, not by
     round-off.

   **Stopping test without the Varah bound.** The solver stops on the true residual,
   `max_i |r_i|/W_i <= tol S`. The committed field is the flux-form update, so conservation does not
   depend on `tol`. The max-norm error of the linear solve is at most `||A^-1 W||_inf tol S`. For
   `two_point` this factor is at most 1 (an M-matrix with row sums `>= W`). For `quadratic` it is
   not proven, so the operator battery computes it from the assembled matrix (dense LU) on every
   composite case it runs: at most `1 + 1.3e-15` (2D and 3D insulated; 0.83 with the Dirichlet
   wall). It is close to 1, so `tol` keeps the meaning it has on the uniform
   mesh to within that factor.

   Measured spatial error against the continuum mode (relative max norm, Richardson in time,
   `dt ~ dx^2`; 2D refined central box, (r,z) refined region on the axis):

   | mesh | N = 32 | 64 | 128 | 256 | order |
   |---|---|---|---|---|---|
   | uniform 2D | 1.17e-3 | 2.71e-4 | 6.65e-5 | 1.65e-5 | 2.0 |
   | SMR 2D, quadratic | 1.16e-3 | 2.67e-4 | 6.55e-5 | 1.63e-5 | 2.0 |
   | SMR 2D, two_point | 9.94e-3 | 5.36e-3 | 2.87e-3 | 1.53e-3 | 0.9 |
   | uniform (r,z) | 8.07e-4 | 1.98e-4 | 4.94e-5 | | 2.0 |
   | SMR (r,z), quadratic | 8.06e-4 | 1.97e-4 | 4.90e-5 | 1.22e-5 | 2.0 |
   | SMR (r,z), two_point | 1.78e-3 | 9.53e-4 | 4.92e-4 | 2.50e-4 | 0.9-1.0 |

   N = 256 (and the two_point column from 128) on the A100, the rest on CPU. The limited and
   unlimited quadratic closures give the same errors here: no ghost switched on the smooth mode.

   The preconditioner is always built from the two_point matrix (symmetric positive definite):
   the composite V-cycle coarsens every block by the same factor, smooths with a sparse composite
   halo (fine ghost = coarse cell, coarse ghost = coefficient-weighted mean of the fine cells, which
   keeps every level symmetric and conservative), uses block-local transfers (no communication at
   fine/coarse faces) and a dense bottom with the fine/coarse couplings. It is bitwise independent
   of the decomposition. Its iteration counts grow slowly with resolution (A100, 10 stiff steps,
   PCG on two_point, 32^2 blocks: N = 64-1024: 76, 87, 95, 97, 104; Jacobi 1699 to 10228,
   doubling; BiCGStab on the limited quadratic closure: 52, 56, 58, 61 for N = 128-1024, Jacobi
   1658, 3671 for N = 128, 256; (r,z): 60, 66 for N = 128, 256). The solver rebuilds its arrays and the hierarchy when
   `MeshRefinement::mesh_generation` changes (any regrid or load balance), at the start of the
   step; stage 4 tests it on AMR. 3D cylindrical (r,phi,z) composite meshes are refused: the x3
   flux correction there is a plain mean over sub-faces of different area.

**Stages and gates.** Each stage is one PR, tested and merged before the next.
1. PCG + Jacobi on the uniform mesh, single and multi-block, MPI. Tests: manufactured linear
   diffusion (first order in time, second in space, Cartesian and (r,z)); conservation to round-off;
   agreement with the explicit operator as `dt -> 0`, lagged and with converged Picard at
   `dt ~ 1e4 dt_exp`; maximum principle at `dt >> dt_exp`; the assembled operator (diagonal,
   symmetry, M-matrix signs, row sums, positive definiteness, Dirichlet fixed point) in Cartesian
   1D/2D/3D, (r,z), (r,phi) and (r,phi,z); 1 vs 4 MPI ranks equal within the solver bound; GPU (A100).
2. Multigrid preconditioner; resolution-independent iteration counts. Tests:
   - The fitted iteration exponent `p` must be below 1/2, the midpoint between the Jacobi-PCG
     prediction (`p = 1`) and the multigrid one (`p = 0`). Jacobi is run alongside with `p > 1/2`.
     This test only shows that the method behaves like multigrid and not like Jacobi. The levelling
     off at large `N` is recorded A100 evidence (the table above).
   - The multigrid field equals the Jacobi field within the solver bound, with power-of-two and
     24^2 blocks.
   - The assembled `M^-1` is symmetric within a stated round-off allowance and positive definite in
     all eight operator geometries.
   - `M^-1` is bitwise the same on 1, 2, 3 and 4 MPI ranks, including periodic wrap.
   - GPU (A100).
3. AMR/SMR composite levels; conservation across levels. Tests (`test_unit_fld_implicit_smr_*`):
   - patch test: a linear field has zero flux divergence (quadratic: any refinement, Cartesian
     directions and z; two_point: strip refinement), round-off;
   - the assembled operator: row sums `V/dt`, column sums of `A - W` zero; `||A^-1 W||_inf`
     computed; two_point also symmetric, M-matrix signs, positive definite, `||A^-1 W||_inf <= 1`;
     `M^-1` symmetric and positive definite;
   - conservation to round-off (with the floor energy) and `E >= efloor` on the nonlinear front;
     two_point also the maximum principle;
   - a steep front crossing a fine/coarse face both ways (2D, (r,z)): no floor energy for the
     limited quadratic and two_point; the unlimited quadratic must need the floor (the case is
     sensitive);
   - spatial order: quadratic > 1.5 (closer to 2 than to 1); two_point converges;
   - `A` and `M^-1` bitwise identical on 1, 3 and 4 MPI ranks; GPU (A100).
4. Wiring (`fld_implicit`), the Marshak and multigroup-front oracles, and radiation-on B1 to
   stagnation on the A100, compared with the explicit path over 0-52 ns.

**Stage 4: wiring, defaults and policies (#330).**
- **Wiring.** `<mhd> fld_implicit = true` (default false; nothing is built when off, so default
  runs are byte-identical) builds one `ImplicitDiffusionSolver` on the grey operator.
  `MHD::AdvanceFLD` is the one call site: the Lie FLD task, the `erad` Strang halves and the unit
  pgens call it, and it runs `parabolic::ImplicitSplitStep` in place of the RKL2 super-step. The
  matter coupling stays as it is (operator split, Strang-wrapped).
- **Parameters and defaults** (`<mhd>`):
  - `fld_implicit_tol` 1e-8;
  - `fld_implicit_maxit` 500;
  - `fld_implicit_npicard` 20;
  - `fld_implicit_picard_tol` 20 tol;
  - `fld_implicit_picard_fail` `accept`;
  - `fld_implicit_precond` `mg`;
  - `fld_implicit_mg_nu` 2;
  - `fld_implicit_cf_interp` `quadratic`;
  - `fld_implicit_report` 0 (> 0: rank 0 prints the solver counters every N steps).
- **Tolerance policy.** The stopping test uses the true residual of the scaled system
  `W^-1 A x = W^-1 b`. Computed in floating point, its error in row `i` is at most
  `gamma_{n+1} (|W^-1 b|_i + (|W^-1 A||x|)_i)` (Higham 2002, sec. 3.5; `n <= 15` stencil terms,
  unit round-off `u = eps/2`, so `gamma_16 <= 8.1 eps`). Here `kappa_row = max_i (2 d_i/W_i - 1)`
  is the row Gershgorin bound of `W^-1 A`. Since `b = A x*`, both terms are at most
  `kappa_row S`, so the residual cannot be resolved below about `2 gamma_16 kappa_row S`, roughly
  `16 eps kappa_row S`. A tolerance below that level is not reachable and the solve stalls; this
  was measured on the first B1 step at tol 1e-8 with `kappa_row = 1.3e6`. So the tolerance in
  force is `tol_eff = max(tol, 64 eps (kappa_row + 1))`, evaluated at every setup: the
  `16 eps` level times a safety factor 4. The factor 4 is a heuristic margin, chosen once and not
  tuned to a test: the rounding of the iterates and the gap between the recursive and the true
  residual (Greenbaum 1997, SIAM J. Matrix Anal. Appl. 18, 535) are not bounded by a constant.
  On a composite mesh with the quadratic closure, `d` comes from the two-point preconditioner
  rows, so there `kappa_row` bounds the preconditioner matrix and is only an approximation for
  the operator. The solves where the floor raised the tolerance are counted (`tol_raised`). When an
  attempt is redone at `dt/2`, its `tol_raised`, `max_tol_eff` and limiter re-solve counts are
  dropped; its iterations stay in the total, which measures the work done.
  The Picard stop is `max(picard_tol, 20 tol_eff)`, as in stage 1. `kappa_row` is at most the
  global `kappa` of stage 1 and is much smaller in (r,z), where the cell volumes differ.
  - Measured on B1 (288x4x128, A100): `kappa_row` up to 1.3e6, so `tol_eff` reaches 1.87e-8 in
    the early steps.
- **Non-convergence.**
  - **Linear solve.** If a linear solve does not reach `tol_eff` in `maxit` iterations, the step
    is redone as two steps of `dt/2`. This recurses at most 10 times (`ImplicitSplitStep`), as
    the #255 guard does for RKL2; beyond that the run stops. The halvings are counted. A Picard
    failure under `fatal` stops the run at once, because halving does not help it (below).
  - **The scheme is linearly implicit.** The implicit grey FLD step is the lagged-coefficient
    backward-Euler step of Turner & Stone 2001 and Howell & Greenough 2003. Picard passes are an
    accuracy improvement on that step. Picard convergence is not guaranteed while the Larsen
    limiter is saturated.
  - **Picard, and why it is not always run to convergence.** Each pass is itself a linearly
    implicit (lagged-K) backward-Euler step: conservative in flux form, first order, and with the
    M-matrix properties. With `accept`, a step that has not converged after `npicard` passes keeps
    its last pass and is counted (`picard_unconverged`, with the largest remaining change).
    Converged Picard was first made fatal, then made to halve `dt` on failure. That did not work
    on B1:
    - Where the Larsen limiter saturates (free streaming), the lagged iteration contracts slowly.
      On the first B1 step (`dt = 0.077 ns`, `kappa_row = 1.3e6`) the change falls by about 0.6
      per pass, from 1.4e-2 to 3.0e-7 in 20 passes.
    - Halving `dt` does not speed it up while `dt` stays far above `dt_exp`. At `dt/1024` the
      change after 20 passes was still 6.8e-7.
    - After the first steps, Picard converges in 2 to 4 passes (B1).

    So `accept` is the default (approved by the owner on 2026-12-18) and `fatal` is the strict
    option. A Newton-Krylov or Anderson-accelerated iteration is the follow-up (#446) if B1 needs
    tighter nonlinear convergence.
  - **Run summary.** Every run prints a summary line at the end (rank 0):
    - `advance_calls`: the `AdvanceFLD` calls, 2 per cycle with Strang;
    - the iterations;
    - the number of unconverged Picard steps and the largest final Picard change;
    - `at_cycle_time`: `t^n` of the cycle in which that largest change occurred;
    - the halvings and the solves with a raised tolerance.

    All of these come from globally reduced values.
  - **Test of an accepted step.** `test_unit_fld_implicit_cpu.py` (j) runs 3 passes where
    convergence needs 43 to 55. The unconverged steps are counted. The insulated front still
    conserves `sum V E` within the pgen's round-off bound and passes its positivity checks.
    Against the RKL2 reference, the accepted step's L1 error must not exceed that of the
    published one-pass lagged step at the same `dt`. This is a regression ordering check, not a
    proven bound. Measured: 1.92e-2 accepted, 5.62e-2 lagged (a 2.9x margin), and 1.56e-2 with
    converged Picard.
- **Bottom solve.** The bottom solve of the multigrid V-cycle now uses an envelope Cholesky factor
  after a reverse Cuthill-McKee ordering (George & Liu 1981, ch. 4), in place of the dense
  factor:
  - cost: `sum_i w_i^2` instead of `N^3/3`;
  - on B1 (2304 bottom unknowns) the whole implicit step became 9x faster (3 ns of B1: 84 s to
    9 s);
  - it is still computed from the gathered matrix on every rank, so `M^-1` stays bitwise
    independent of the decomposition.
- **Tests.**
  - `test_verify_fld_implicit_marshak_{cpu,mpicpu}`: the erfc Marshak wave through the MHD
    wiring at `dt = 170 dt_exp`, first order in `dt`; static SMR; dynamic AMR with the solver
    rebuilt after each regrid (conservation asserted to 5e-9, measured 1.2e-14); 1 vs 4 ranks
    within `n 2 (2 tol + picard_tol) S / contrast`. That bound assumes Picard contracts by at
    most 1/2 per pass, so its Picard part is a regression tolerance. The tests assert no
    halvings, converged Picard and `tol_raised = 0`.
  - With the option off, nothing is built and the key is not added to the parameter dump, so
    default runs are unchanged.
  - The multigroup-front oracle (`test_verify_multigroup_front_mol_cpu`) belongs to the
    multigroup port (#442), because the implicit backend is grey only.
  - Follow-up #443: build the SMR composite halo of the multigrid once per mesh generation.
