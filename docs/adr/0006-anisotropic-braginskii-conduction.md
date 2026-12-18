# Anisotropic (magnetized) Braginskii thermal conduction

**Context.** In MagLIF the axial `B_z` (premagnetization, compressed to ~10³ T) thermally insulates the
hot fuel from the cold liner *across* field lines — this directional insulation is the operating
principle of magneto-inertial fusion. AthenaK has only isotropic conduction, which would unphysically
bleed fuel heat radially. The verification anchor ([[maglif-verification-anchor]]) uses magnetized
Braginskii electron+ion conduction with a Bohm-like anomalous term.

**Decision.** Implement **anisotropic Braginskii electron and ion thermal conduction** with parallel and
perpendicular components: `q = −κ∥ b̂(b̂·∇T) − κ⊥(∇T − b̂(b̂·∇T))`, `κ∥/κ⊥ ~ (ω_cτ)²`. Coefficients from
**analytic Braginskii formulae** (functions of `T`, `n`, `Z`, `lnΛ`, magnetization `ω_cτ`) plus the
**Bohm-like anomalous cross-field term** (`ν_bohm = 16 ω_ce`). Apply the **Larsen flux limiter** on the
field-aligned flux and **Sharma–Hammett (2007) monotonic slope limiters** to prevent unphysical
cross-field heat leakage on the grid. Integrate via **RKL super-time-stepping** (ADR-0001) — anisotropic
diffusion is RKL's canonical use case (Vaidya 2017). Port the operator + limiters from Athena++/PLUTO.

**Deferred.** The antisymmetric **Righi-Leduc `b̂×∇T` cross-term** — small for heat flux; its more
important thermoelectric cousin **Nernst** is extended-MHD (scoped out in [[adr-0003]], needed for
verification benchmarks 5–6). Both come together when extended MHD is added.

**Rejected.** Isotropic conduction with a scalar magnetization cap — misses the directional field-line
insulation that defines MagLIF.

**Amendment (#232, 3T consistency 2/4) -- two-temperature conduction.** Under the 3T formulation
(ADR-0002) the single-temperature operator diffused only `E_tot`, so conducted electron heat landed on
the ions (`e_ion` is recovered by subtraction) and `T_e` never felt electron conduction. The opt-in
`<mhd> acond_ele_energy` (default off => byte-identical) makes the operator two-temperature:
electrons conduct `q_e(κ_e(T_e), ∇T_e)` into `e_ele` and `E_tot`; ions conduct `q_i(κ_i(T_i), ∇T_i)`
into `E_tot` only, so each species keeps its own heat. Each species flux uses the same Sharma–Hammett
transverse slopes and the same Larsen form, with its own `R` (the electron flux saturates on the
electron gradient). Species temperatures: the tabulated `T_e`, `T_i` (`acond_eos_aware` required);
on the ideal EOS `f_s (γ−1) e_s/ρ` with `f_e=(1+Z)/Z`, `f_i=1+Z`, which maps each species onto the 1T
code-temperature scale `(γ−1)e_int/ρ=(1+Z)kT/m_i` that `acond_temp_conv` calibrates (at `T_e=T_i`
the species temperatures equal the 1T one, so `temp_conv` keeps its meaning). The explicit-dt bound
uses each species' heat capacity `d e_s/d T_s` (tabulated `ρ c_v,s`, with a 0.5 safety factor).
The issue text asked to keep the total-energy update unchanged; the adversarial review showed that
keeping the ion share on `∇T_e` heats or cools the ions with electron gradients (e_ion can go
negative at a T_e peak with cold ions), so the total flux is the sum of the two species fluxes.
Coulomb log: `acond_lnlam` (or `CoulombLog` at the species temperature) for both species.
Larsen: by default one `acond_vfs` for both species, so the ion flux (whose `R` is
~`sqrt(m_e/m_i)` of the electron one) practically never saturates (measured: the shared cap that
cuts the electron heat moved 3x changes the ion heat moved by 0.1%). **Decision (#281):** keep the
shared speed as the default (byte-identical), and add `acond_vfs_ion` for the ion flux alone
(read only when set). The physical ion free-streaming speed is ~`sqrt(m_e/m_i)` of the
electron one, so a run that wants the ions capped sets it about that much smaller; it does not
touch `e_ele`. Where `e_ion` is not a
resolved positive share of `e_int` (below 1e-8, subtraction noise) the ions do not conduct.

**Limits (#395) -- two-temperature conduction at the cold edge of a tabulated EOS.** Owner decision
(2026-12-18): no electron-neutral collision model for now; decks that turn on `acond_ele_energy` with
a tabulated EOS start every cell at T ≥ 1 eV (including the minimum of a temperature seed). Reason:
κ_e is Spitzer-Braginskii, κ_e ∝ γ₀ T_e^{5/2}/(Z lnΛ) once n_e = Z n_i cancels (Braginskii 1965),
evaluated at the fixed calibration Z, while the explicit-dt bound uses the table c_v,e, which
vanishes with the table Z̄ (Be at 0.2 eV: Z̄ = 2.1e-14, c_v,e = 5.3e-7 J/g/eV). The two disagree
wherever Z̄ < 1 (on Be up to ~10 eV at solid density), but the stiffness blows up below ~1 eV (B2
Stage-2 deck 30-150x slower at 0.2 eV than at 1 eV), so 1 eV is an operating floor chosen for cost,
not a validity boundary. Switching κ_e to the table Z̄ makes it worse (diffusivity ∝ 1/Z̄²; with
γ₀ fixed at 3.1616 by default, or the #311 γ₀(Z) clamped at Z = 1, κ_e ∝ 1/Z̄ for Z̄ < 1): the
physical κ_e → 0 comes from electron-neutral scattering (e.g. Lee & More 1984, Desjarlais 2001), a
material model (#278). At a fresh start the code prints a WARNING naming #395 when two-T conduction
on a tabulated EOS starts any cell below 1 eV with Z̄ < 1 (`WarnColdTwoTempStart`); the ideal-EOS
path has a fixed Z and a constant c_v,e and is not checked. Numbers and tests: docs/verification.md,
"Operating limit".
