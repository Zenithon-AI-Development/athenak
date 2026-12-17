# The faithful B1 growth residual is bounded by three reference-model-set wiring/consistency gaps, not material strength

**Context.** ADR-0011 fixed the *attribution* of a faithful-benchmark shortfall: the residual is
bounded by the reference (Ellison/FLASH, arXiv:2504.10760) model set — tabulated 3T EOS, electron/ion
conduction, resistivity, gray radiation diffusion — and **material strength is excluded** (FLASH
matched B1 strengthless). Issue #175/[P6] then asked the next question: *enable that model set in the
faithful tabulated-3T B1 run (`inputs/maglif_b1_sinars.athinput`), one operator at a time, and see
whether the amplitude(t) growth gap closes.* The operators exist as operator-split modules (#108/#110/
#116, ADR-0001/0006/0009) and the coupled stack runs cleanly on GPU since #139. The investigation found
that **none of them yet alters the tabulated B1 implosion faithfully**, for code-structural reasons —
not because the physics is wrong, but because the production `maglif` pgen does not yet *couple* each
operator to the live, tabulated MHD state:

1. **Resistivity (`resb_operator_split`) is inert.** The operator advances a *standalone* `bphi`
   array (`mhd.cpp` realloc; `mhd_tasks.cpp` `OperatorSplitResistiveBphi`/`SF_BPHI`) that the `maglif`
   pgen never fills from — nor writes back to — the live MHD face field `b0.x2f` (where `maglif.cpp`
   sets the driven `B_phi`). Only the dedicated resb diffusion/unit-test pgens populate it. So with
   `eos=tabulated_3t` the resb step diffuses a zero field and the implosion is unchanged.
2. **Gray FLD (`fld_operator_split`) is inert** on the gas. It diffuses a *standalone* `erad` the
   `maglif` pgen never sources; without `mrad_coupling` it never touches the gas energy at all.
3. **Conduction (`acond_operator_split`) is EOS-inconsistent.** It acts on the live `u0` IEN but
   recovers temperature as `T = (gamma-1) eint/rho` (`aniso_conduction_operator.cpp` `TempMHD`,
   `gamma` = the ideal-gamma bookkeeping value), which is **not** the tabulated_3t electron/ion-split
   temperature. It changes the gas, but via an ideal-gamma closure inconsistent with the faithful EOS.
4. **Matter-radiation coupling (`mrad_coupling`) is inert in practice, and EOS-inconsistent.** It
   exchanges `erad <-> IEN` with a **constant** heat capacity `mrad_cv` (`e_gas = c_v T`,
   `mhd_tasks.cpp`), not the tabulated closure — but it has nothing to exchange against because
   `erad` is never sourced (gap 2), so `fld+mrad` leaves the implosion **bitwise identical** to
   baseline (measured). The EOS-inconsistent `c_v` only bites once `erad` is sourced.

Additionally every operator coefficient (`resb_eta`, `acond_kappa_conv`, the `fld_*`/`mrad_*` set) is
an **uncalibrated placeholder** in code units — there is no Spitzer/Braginskii/IONMIX-opacity SI
calibration analogous to the #174/ADR-0010 drive calibration.

**Decision.** Per the ADR-0011 gate (upstream anchors cleared: the closed-form magnetic-pressure
calibration anchor, implosion timing, 1D-stays-1D + two-grid convergence — all operator-independent or
verified to still hold), the **faithful B1 amplitude(t) growth residual is attributed to three
reference-model-set engineering gaps, all of which must be closed before any operator can faithfully
move the verdict**:

- **(a) Couple `resb`'s `bphi` to the live `b0.x2f`** in the `maglif` pgen (copy-in before the
  super-step, write-back after), so resistivity diffuses the *driving* azimuthal field.
- **(b) Source the FLD `erad`** from the gas state in the `maglif` IC / per-step, so radiation is fed.
- **(c) Make `acond` temperature and `mrad` heat capacity EOS-aware** — read `T` and `c_v` from the
  tabulated_3t closure rather than the ideal-gamma relation — so conduction and matter-radiation
  coupling are thermodynamically consistent with the faithful EOS.

All three are **within the reference's model set** (conduction / resistivity / radiation); **none is
material strength** (ADR-0011 still holds). They are filed as a follow-up with this evidence. Until they
land, the faithful B1 amplitude(t) comparison stays **reported (binding=False)**: enabling the operators
on `tabulated_3t` either leaves the curve unchanged (resb, fld, fld+mrad — inert) or shifts it
through an ideal-gamma closure (acond) that is not the faithful physics, so neither can flip the
gate to binding.

**Consequences.** The per-operator experiment is wired as a permanent regression
(`test_verify_maglif_b1_operators_gpu.py`): it enables each operator one at a time on the faithful B1
setup and asserts the structural attribution facts above (resb, fld and fld+mrad leave the
seeded-mode amplitude *bitwise identical* to baseline; only acond changes it, while staying finite),
recording each amplitude(t) oracle
verdict in the scorecard. The faithful baseline benchmark (`test_verify_maglif_b1_sinars_gpu.py`) is
unchanged. Closing the B1 gap (#120 AC#2) requires the three gaps above, not strength. Complements
ADR-0011 (attribution policy), ADR-0010 (faithful units), ADR-0009 (composite Strang/RKL2 super-step).

---

## Update (2026-06-03, #181/[P7a]): gap (a) closed — `resb` coupled to the live `b0.x2f`

The first of the three gaps is now closed. The `maglif` faithful-B1 setup couples the resb
operator's standalone `bphi` to the live driven azimuthal face field `b0.x2f`: when the new
`<mhd> resb_couple_b0` knob is on, every resb RKL2 super-step (both the full-step
`OperatorSplitResistiveBphi` task and the Strang-half `StrangParabolicHalf` `SF_BPHI` branch) is
bracketed by a **copy-in** (`b0.x2f → bphi`, `MHD::CoupleResbBphiFromB0`) before and a **write-back**
(`bphi → b0.x2f`, `MHD::CoupleResbBphiToB0`) after, so resistivity diffuses the *driving* `B_phi`
rather than a decoupled zero field. The copy-in/write-back mirror the maglif IC face layout (B_phi is
the x2-face field, uniform in phi for the axisymmetric column; the top x2-face of the last phi cell
is set at `j==je`). The total energy `u0(IEN)` is left unchanged across the super-step, so the next
`ConsToPrim` recovers the magnetic-energy decrement as gas internal energy (Ohmic dissipation);
making that flow EOS-consistent for `tabulated_3t` is gap (c)/#183 and the SI `η` calibration is
#184/[P7d].

The knob is **gated off by default** (`resb_couple_b0=false`), read only inside the
`resb_operator_split` setup block, so every existing run — including the resb unit/verification pgens
that fill their own `bphi` IC (`resb_bphi_multiblock`, `cyl_bphi_diffuse`) and the operators-off
maglif baseline — stays **byte-identical**. `test_verify_maglif_b1_operators_gpu.py` flips the `resb`
case from `inert:True` to **ACTIVE** (seeded-mode amplitude(t) ≠ baseline, while its `pert_amp=0`
control stays exactly 1-D — radial `B_phi` diffusion preserves axisymmetry). Gaps (b) #182 and (c)
#183 remain; the paper-resolution amplitude(t) oracle re-attribution stays #120 AC#2.

---

## Update (2026-06-03, #182/[P7b]): gap (b) closed — FLD `erad` sourced from the gas state

The second gap is now closed. The `maglif` faithful-B1 setup **sources the grey-FLD radiation
energy `erad` from the local gas state** at the IC: when the new `<mhd> fld_source_erad_from_gas`
knob is on, the IC kernel computes the LTE grey energy `a*T^4` at the cell temperature (the
faithful `tabulated_3t` temperature in eV; the coupling's `T = e_int/c_v` on the ideal path) and
**partitions it OUT of the gas internal energy** (`u0(IEN) -= erad`, conserving `E_gas + E_rad`),
filling the standalone `erad` array the FLD operator diffuses. The partitioned amount is capped to
half the local gas thermal energy so the gas stays positive — the coefficients (`mrad_arad`,
`mrad_cv`) are still uncalibrated placeholders (SI calibration is gap-adjacent #184/[P7d]) — and the
cap also makes `erad` track the gas energy into the low-density vacuum, giving FLD a real gradient
at the liner edge to diffuse. Because the radiation energy is now drawn FROM the gas, the gas state
(hence the seeded-mode amplitude(t)) differs from the FLD-off baseline **even without coupling**, so
gray-FLD alone is no longer inert; and `mrad_coupling` now has a real, spatially-structured field to
exchange against (`erad ↔ IEN`, point-implicit, conserving `E_r + e_gas`). The radiation constant
`a` and heat capacity `c_v` are read from the same `<mhd> mrad_*` params the coupling uses (present
in the athinput regardless of `mrad_coupling`), so the `fld` (no-coupling) and `fld+mrad` runs source
the *same* field.

The knob is **gated off by default** (`fld_source_erad_from_gas=false`), read only when grey FLD is
live (`pfld_op != nullptr`); when off, the previous uniform radiative-equilibrium seed runs instead,
so every existing FLD run that leaves the knob off — the coupled smoke/B3 stack, the FLD unit pgens —
stays **byte-identical**, and FLD-off runs (no `erad` array) are untouched.
`test_verify_maglif_b1_operators_gpu.py` flips the `fld` and `fldmrad` cases from `inert:True` to
**ACTIVE** (seeded-mode amplitude(t) ≠ baseline, while each `pert_amp=0` control stays exactly 1-D —
the radial radiation sourcing preserves axisymmetry). Only gap (c) #183 (EOS-aware `acond` `T` and
`mrad` `c_v`) remains; the paper-resolution amplitude(t) oracle re-attribution stays #120 AC#2.

---

## Update (2026-06-03, #183/[P7c]): gap (c) closed — `acond` `T` and `mrad` `c_v` EOS-aware

The third and last consistency gap is now closed. On the faithful tabulated_3t setup both
operators recover their thermodynamics from the **same tabulated EOS closure `ConsToPrim2T`
uses**, rather than the ideal-gamma bookkeeping relation:

- **Conduction (`acond_operator_split`).** When the new `<mhd> acond_eos_aware` knob is on the
  anisotropic-conduction temperature recovery (`anisocond::EosAwareTemp::Temp`) inverts the
  *electron* temperature from the tabulated closure, `T_e = table.Te(rho, e_ele/rho)` — the
  electron internal energy density rides the first passive scalar (ADR-0002), and electron
  conduction is the dominant Braginskii channel — instead of the ideal-gamma value
  `T = (gamma-1) eint/rho`. The operator keeps its single-temperature flux structure; only the
  closure that turns `(rho, e)` into the conducted `T` changes. The flux divergence stays
  conservative, so no spurious energy is created.
- **Matter-radiation coupling (`mrad_coupling`).** When the new `<mhd> mrad_eos_aware` knob is on
  the per-cell volumetric heat capacity in the point-implicit `e_gas <-> erad` exchange is the
  tabulated closure value `c_v = rho*(c_v,e(rho,T_e) + c_v,i(rho,T_i))` (the same per-species heat
  capacities the table feeds the closure), instead of the constant `mrad_cv` placeholder. The
  backward-Euler exchange still conserves `E_r + e_gas` exactly for any `c_v > 0`.

Both knobs are **gated off by default** and gated to the tabulated path (an ideal/isothermal run
leaves them off — the table is empty there — and warns if requested), so every existing `acond` /
`mrad` run stays **byte-identical** (the default `EosAwareTemp` returns exactly the old `TempMHD`
value; the default coupling uses the constant `mrad_cv`). A new red-first CPU unit test
(`maglif_eos_aware_operators_test`, `test_unit_maglif_eos_aware_operators_cpu.py`) loads the real
aluminum IONMIX table, asserts the EOS-aware conduction temperature **equals** the tabulated `T_e`
closure (and recovers the node temperature it was filled at) while the ideal-gamma value is grossly
inconsistent with the eV closure (RED meta-check), and asserts the EOS-aware grey-coupling `c_v` is
the positive tabulated value, **not** the constant placeholder.

All three reference-model-set gaps (a)/(b)/(c) are now closed; the remaining piece is the **SI
calibration** of the operator coefficients (`resb_eta`, `acond_kappa`, the `fld_*`/`mrad_*` opacity
set) — gap (d), #184/[P7d] — after which the paper-resolution amplitude(t) oracle re-attribution
(#120 AC#2) can be re-run on a fully consistent, calibrated model set.

**3T consistency (#231-#234).** The operators must also put their energy into the right
species. With `mrad_ele_energy` (#233) the grey matter-radiation exchange is with the electrons:
the backward-Euler balance `ρe_e(ρ,T) − e_ele + b(aT⁴ − E_r) = 0`, `b = β/(1+β)`, is solved for
`T_e` on the table's own electron energy (no linearisation, so `e_ele` stays on the table and above
its floor `ρe_e(ρ,T_min)`; the closed-form quartic with the constant `mrad_cv` on the ideal EOS), and
the exchanged energy is applied to `e_ele` and `E`, so `E_gas+E_rad` is conserved and `e_ion` is
untouched. The default (off) keeps the legacy `e_gas` exchange with `ρ(c_v,e+c_v,i)`, whose heat
lands on the ions by subtraction. Cells with `ρ ≤ 0` or `e_ele ≤ 0` skip the exchange; electrons never cool
below the table floor (or heat above its ceiling) in one step, while a cell at the floor can still
absorb. The faithful B1 deck turns it on together with the e-i equilibration
(#234), which gives the ions their path to the radiation.

With `eiq_coupling` (#234) electrons and ions exchange energy collisionally as a point-implicit
operator-split source (Strang: half steps outside the coupling; Lie: one full step per cycle):
`Q_ei = 3(m_e/m_i) n_e k_B (T_e − T_i)/τ_e`, with the Braginskii/NRL `τ_e` and the Lee & More (1984)
Coulomb logarithm `lnΛ = max(2, ½ ln(1 + b_max²/b_min²))` as in the paper's model set. Fidelity
note: `λ_D` and `b_min` use the classical `T_e`; Lee & More replace it by `(T_e² + T_F²)^½` in
degenerate matter (see the decision below: the effect on `lnΛ` is small here). On the tabulated path `T_e`, `T_i`,
`Z̄(ρ,T_e)` and `c_v,s` come from the table, and the step is capped at the exchange that equalises
the table temperatures when the step is stiff (`dt K (1/C_e + 1/C_i) ≥ 1`). The cold IONMIX `Z̄` is
≈0 below ~1 eV (no free electrons, no coupling in the cold liner); `eiq_zbar_floor` (default
`eos_deg_zstar`, #209) floors it. Like every split operator, the half steps that run after the
last ConsToPrim do not refresh `w0` or the derived temperatures; the next hydro stage sees them
only through `u0` (#287). Coulomb logs differ by operator: the exchange uses Lee–More (floor 2), while
conduction and resistivity use the fixed `si_calib_lnlam`. **Deck decision (#283):** the faithful
B1 model set has `eiq_coupling` and `mrad_ele_energy` on, and the deck now has both on.
`mrad_ele_energy` acts only where `mrad_coupling` is on (the fld+mrad operator leg and the
coupled radiation test), so in the B1 Layer-2 run the change comes from the exchange alone
(the snapshot recapture is deferred to the B1 recapture train, #325). The operator-attribution GPU test holds the exchange fixed: it is
on, with the same Strang half steps, in the baseline (now run `strang_split=true`) and in every
operator leg, so each leg's change is that operator's effect in the presence of the exchange
(interaction included). A separate `eiq` leg turns the exchange off against the same baseline
and records its own effect.

**Degeneracy (`T_F`) decision (#283):** keep the classical `T_e` in `λ_D` and `b_min`. Replacing
it by `(T_e² + T_F²)^½`, `T_F = ħ²(3π²n_e)^{2/3}/(2 m_e k_B)`, changes `lnΛ` only where the
classical value is already near the floor. Computed (Python, CODATA) for solid-density Al
(`n_e = 1.8e29 m⁻³`, `Z = 3`, `T_F ≈ 11.6 eV`) at `T_e = T_i`: 1, 10 and 30 eV give 2 (the floor)
in both forms; 100 eV gives 2.402 vs 2.409; 300 eV gives 3.497 vs 3.498. For `n_e = 6e28`,
`Z = 1`, 30 eV: 2.298 vs 2.315. The largest change sits just above the floor: up to ~0.7% at
solid density (`Z = 3`, ~67 eV), ~1.5% at 3x solid, ~3% at 10x and ~4% at 16x compression.
At solid density the liner sits on the floor 2 in both forms below ~65 eV. A few percent in
`lnΛ` is within the model error of the Spitzer/Lee–More rate, so it is not worth a second code
path now. (The larger degeneracy effect is Pauli blocking in `τ_e`, also omitted; see the `Z̄`
note below for why the cold liner is insensitive to the rate.)

**`Z̄` floor decision (#283):** `eiq_zbar_floor` defaults to `eos_deg_zstar` (3 in the B1 deck),
so the cold liner has 3 electrons per ion in the exchange. This is intended: solid Al has three
free (conduction) electrons per atom, while the cold IONMIX `Z̄ ≈ 0` counts only thermally
ionized ones. With the floor, `n_e` is the conduction-electron density and `lnΛ` sits at its
floor of 2. The Spitzer form is an approximation there: the true cold-metal coupling is
electron–phonon, and the Spitzer rate at the floor is orders of magnitude faster. Both
equilibrate in well under a nanosecond (electron–phonon times are ~0.1–1 ps), far shorter
than the hydro time, so the cold liner's `T_e = T_i` lock (which the stiff cap enforces) is
the physically right outcome either way. The floor also gives 3 electrons per ion to cold,
low-density vapour or gap material, where `Z̄ ≈ 0` is physical; the mass there is negligible.
