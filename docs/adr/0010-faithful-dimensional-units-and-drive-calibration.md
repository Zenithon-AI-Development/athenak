# Faithful dimensional benchmarks: one consistent code-unit system, conversion only at the EOS-table boundary

**Context.** The Ellison benchmarks ([[maglif-verification-anchor]]) are run as *faithful dimensional*
setups (real geometry, the measured z2173 drive, tabulated 3T EOS), not code-unit surrogates
([[benchmarks-run-as-surrogates-not-faithful]]). Three dimensional inputs must coexist consistently:
the IONMIX EOS table (physical CGS: specific energy in erg/g, T in eV, rho in g/cc), the load-current
trace (`tst/inputs/z2173_current.dat`, columns `time [ns]`, `current [MA]`), and the magnetic drive
`B_phi = mu0*I/(2*pi*r)` (Heaviside-Lorentz, `mu0=1`). With `length_cgs` (1 mm) and `density_cgs`
(material solid density) fixed and `mu0=1`, **`velocity_cgs` is the only remaining free knob**, and the
EOS table currently loads in raw physical units with nothing bridging it to the code-unit evolved
quantities ([[ionmix-eos-built-not-wired]], [[b1b4-faithful-run-still-ideal-eos]]).

**Decision.** Everything internal is in **one AthenaK code-unit system**; physical CGS appears *only* at
two boundaries — the EOS-table lookup and post-run reporting.
- **`velocity_cgs` is a numerical-conditioning knob, not a measurement.** Any consistent choice yields
  identical physics; pick it so code numbers are O(1) (e.g. code time unit ~ 1 ns over a ~100 ns run).
- **Convert at the EOS-table boundary, both directions.** Scale the loaded IONMIX table into code units
  **once at load** (per `eos_table_3t.hpp` "a reader sets the units when it fills the table"): specific
  energy `/ velocity_cgs^2`, pressure `/ (density_cgs*velocity_cgs^2)`, density axis `/ density_cgs`.
  The **temperature axis stays in eV** (T is a derived diagnostic, not an evolved conserved variable;
  k_B conversions live only where T meets energy). Every lookup — solver `ConsToPrim2T` *and* the pgen
  initial conditions — is then natively code-unit. One conversion point, consistent everywhere.
- **Initial conditions use the table, not an ad-hoc `p0`.** Set a physical initial temperature per
  material (`T_e=T_i=T_init`, a cold LTE start, clamped up to the table T floor), look up per-species
  specific energies, and fill both total energy and the `e_ele` passive scalar.
- **Drive trace converts on load:** `time [ns]` -> code time, `current [MA]` -> code current via the
  unit factors derived from the chosen system (`mu0=1` is left untouched).
- **Validate the whole chain with one closed-form anchor:** peak drive magnetic pressure `B^2/2` at
  `r_out` must match `mu0*I^2/(8*pi^2*r^2)` (~5 Mbar at 20 MA / 3.47 mm). Any unit error in *any*
  conversion breaks this single check (Layer-1 independent oracle, [[verification-anchoring-gap]],
  ADR-0008).

**Rejected.** Pinning `velocity_cgs` to a physical reference (a measured implosion velocity, or pressure
unit = exactly 1 Mbar) — rejected as false precision; the degrees of freedom are honestly "one free
conditioning knob + one physical anchor test". Per-lookup unit conversion in the hot c2p path — rejected
for a single load-time scaling pass instead.

## Addendum (#287 item 3): multigroup FLD opacity and constants in code units

Before #287 the multigroup path broke the single-unit-system rule in two places. The
group opacities from the text IONMIX reader (`chi_g = rho_bg kappa_g`, 1/cm) were used as
1/code length; only the cn4 reader (#217) multiplied them by `length_cgs`. And
`mgfld_c_light`, `mgfld_arad` and `mgfld_kboltz` were hand-set numbers that nothing
checked against `<units>`.

- **Both readers convert chi.** Both table formats are IONMIX units (g/cc, cm^2/g, eV),
  so the frozen transport `chi_g` and the coupling's Planck `chi_P,g` are multiplied by
  `length_cgs` whenever `<units> length_cgs` is given. A deck with no `<units>` is
  unchanged (length unit 1 cm). Only test decks used the text reader with
  `length_cgs != 1`; `mgfld_coupling_test` lock legs run 10x longer to stay locked.
- **Opt-in `mgfld_constants_from_units`.** With it, `c = c_SI/(velocity_cgs 1e-2)`,
  `a = 8 pi^5 e^4/(15 h^3 c^3)` = 137.202 erg cm^-3 eV^-4 divided by the code energy
  density `density_cgs velocity_cgs^2` (erg/cc), and `k_B = 1`, because on the
  `mgfld_eos_aware` (tabulated_3t) path both T and the group bounds are in eV. Exact SI
  2019 constants (h, c, e) in `operator_si_calibration.hpp`. The flag refuses a deck that
  also sets any of the three (two sources of truth) and refuses the ideal closure, where
  the temperature unit is set by the deck's `mgfld_cv` and is not known to the code.
- **Default off, with a units check.** Without the flag the deck values are used as
  before, but a value that disagrees with `<units>` by more than 1e-6 prints a WARNING.
- **Test:** `mgfld_local_chi_test` battery G checks c, a against CODATA by a different
  route (`a = 4 sigma_SB/c (e/k_B)^4`) and relaxes a hot Al cell to
  `sum_g E_g = a T^4 F` through the real coupling task. That check found a solver bug
  (next item).
- **rtsafe false convergence (fixed).** `MultigroupElectronExchangeTable` and the grey
  `ElectronRadiationExchangeTable` (#233) start at `sqrt(Tmin Tmax)` and used `t - t_new`
  as the step of a geometric bisection. When the first Newton step would leave the
  bracket, the bisection lands on the start point, the step is 0, and the loop stopped at
  the start point with an O(1) wrong exchange (Al at 20 eV: E_rad 1e5x too large). The
  bisection step now reports the bracket half-width, as in Numerical Recipes `rtsafe`.
  A grey leg (`test_direct_tabulated_first_bisect`) and battery G fail before the fix.
  Reach: it needs a cell where the electron energy dominates and the Newton step from
  `sqrt(Tmin Tmax)` falls below `Tmin`. With the hand-set `mrad_arad = 1e-6` of the B1
  GPU legs (`maglif_b1_coupled_radon`, `maglif_b1_operators`) the #287 review found no
  trigger for rho = 1e-4..1 (code) and T_e = 2..100 eV; with the physical a (5.1e-15 in
  B1 units) it triggers at solid density, so it matters most for
  `mgfld_constants_from_units`. The default (coupling off) is not affected.
- **Grey path not changed.** `fld_c_light`, `mrad_arad` and `mrad_clight` are still
  hand-set code units; #398.
