# Ohmic (Joule) heating routed to electrons, consistently with constrained transport

**Context.** AthenaK advances resistive energy as a *conservative Poynting flux* (`OhmicEnergyFlux`:
`dE/dt = −∇·(η(J×B))`), with the resistive EMF `ηJ` (edge-centered, `OhmicEField`) diffusing B via
constrained transport. Joule heating is implicit: as B decays, conserved `E_tot` returns the energy to
internal. In our 3T subtraction (`e_ion = E_tot − KE − ME − e_ele`), that implicit heat lands on the
**ions** by default — physically backwards, since the current is electron-carried. This is the classic
3T MagLIF Ohmic-heating bug.

**Decision.** Keep the conservative resistive flux (total energy conserved, B diffuses correctly) and
add an **explicit electron Joule-heating source** to `e_ele`, computed from the **same discrete edge
current/EMF (`J=∇×B`, `ηJ`) that drives the CT B-diffusion** — i.e. deposit into `e_ele` the *local
(non-transport) magnetic-energy decrement* of the CT update, so electron gain = magnetic loss, the ion
residual is ~0, and total energy stays conserved. Do **not** independently re-discretize `ηJ²` at a
different centering — that mismatch is the energy leak. Resistivity `η` becomes Spitzer/tabulated
`η(ρ,T_e)`, used identically for B-diffusion and electron heating.

**Scoped out (deliberate v1 approximation).** Nernst (B advected by electron heat flux) and
Ettingshausen effects — extended-MHD thermoelectric cross terms — are omitted under the resistive-only
scope. They are known to matter at strongly Ohmic-heated Z-pinch edges (B transport, suppression of e-i
temperature separation); their absence is the most likely "resistive-only isn't enough" surprise and is
the trigger to revisit extended MHD.

**Rejected.** GORGON/HYDRA-style direct internal-energy/temperature equations with explicit `ηj²→e`
and no strict total-energy conservation — simpler partition, but incompatible with the conservative
shock-capturing core chosen in ADR-0002.

**Resistivity transport model (folded in).** `η` is **anisotropic Braginskii `η∥/η⊥`**, from the same
transport-coefficient set as the anisotropic conduction (ADR-0006) — consistent magnetized transport.
Add the **vacuum-resistivity floor** (assign large `η` to cells below a user-set density) to suppress
unphysical currents in low-density/vacuum regions, per the verification anchor
([[maglif-verification-anchor]]). The anisotropic `B_φ` resistive diffusion still uses the special
`1/r²` cylindrical operator + antisymmetric axis ghost (ADR-0004).

**Addendum (#278, 2026-12-17): the EOS table limits are the resistivity model's limits.** The
per-cell `η(ρ, T_e)` (`<mhd> resb_eta_local`, #207) reads `T_e` and `Z̄` from the tabulated 3T
closure. The committed Al IONMIX table (`inputs/ionmix/al-imx-004.cn4`) starts at 1 eV. Aluminium
melts at 0.0804 eV (933.5 K; CRC Handbook of Chemistry and Physics, 97th ed.), so a cold liner
reads `T_e` = 1 eV. It then gets the Lee & More (1984) saturated value: 1.37e-6 Ω m at 2.7 g/cc
with Z = `resb_eta_zbar_min` = 3, as in the B1 and unit-test decks, or 3.0e-6 Ω m with the code
default Z floor of 1. The table's own Z̄ there is 0.015. Solid Al is 2.65e-8 Ω m at 293 K (CRC
Handbook) and 1.09e-7 Ω m at melt (Desai et al. 1984, J. Phys. Chem. Ref. Data 13, 1069). With this
table the solid Bloch-Grüneisen branch (`resb_eta_tmelt_ev`) cannot be reached.

*Decision (owner, 2026-12-17).* No separate cold-material model for now. The model is defined only
inside the table. Below the table edge the table lookups clamp:
- `EosTable3T::InvertTemp` returns exactly `T_min` for any energy at or below `e(T_min)`, including
  zero and negative energies. This holds for both T_e and T_i.
- Forward lookups (`e`, `p`, `c_v` for both species, and `Z̄`) below `T_min` or off the density axis
  return the edge value.

No table value is extrapolated, and for ρ > 0 and finite e no lookup produces NaN. A NaN energy
inverts to NaN (loud). A cell with ρ ≤ 0 is handled by the callers: the η refresh gives it the vacuum
value.

One carve-out is not a table lookup. The opt-in #209 degeneracy-pressure floor (`eos_deg_zstar`,
on in the B1 deck) is a closed-form Fermi pressure `K max(0, ρ^{5/3} − ρ0^{5/3})`. It still rises past
the table's density edge, and `ConsToPrim2T` takes `max(table p_ele, floor)`. That cold-compression
floor predates this decision. Whether it stays under "no material models" is the owner's call;
this addendum does not change it.

`test_unit_resb_eta_local_cpu` battery (I) checks the clamp on the real table, at the floor and
below it. It also checks off-table densities, both species, and the production refresh against
the independent Lee-More closed form.

*Consequence.* Where the true temperature is below 1 eV, the model reads 1 eV:
- Early-time field soak-in through a cold liner is overestimated (η about 50x solid Al at 293 K).
- A cold liner's T_i and ion pressure are floored too. At solid density, n_i k_B (1 eV) ≈ 0.1 Mbar,
  about 2 % of the ~5 Mbar drive anchor.
- A pgen that sets up a liner below 1 eV through the table energies deposits the 1 eV energy.

The B1 deck keeps `resb_eta_local = false`, so no production deck changes. A table that extends
below melt is the route to a reachable solid branch. Revisit this if the owner reopens material
models.
