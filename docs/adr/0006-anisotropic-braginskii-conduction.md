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
