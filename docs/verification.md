# Verification provenance index

This index records the **ground-truth oracle** of every HED verification and unit test, per the
policy in [ADR-0008](adr/0008-verification-provenance-policy.md). Each row states:

- **Test** — the test module under `tst/test_suite/` (directory given per section). One row per file.
- **Layer** — **1** (independent oracle), **2** (AthenaK compared with AthenaK), or **n/a**
  (test infrastructure, no physical result). See ADR-0008.
- **Oracle type** — Layer 1: `analytic`, `literature`, or `other-code`. Layer 2: `self-snapshot`
  (a committed `harness.verify` baseline, or numbers hard-coded from earlier AthenaK runs, is
  binding) or `self-consistency` (no baseline: AthenaK is compared with a control run, a second
  AthenaK code path, or a qualitative signature). n/a: `infrastructure`. `self-consistency` and
  `infrastructure` extend the four ADR-0008 types (see the ADR-0008 amendment). A Layer-1 row may
  also carry binding self-consistency asserts; the Layer is set by the strongest independent
  binding oracle, and the row says which parts are self-consistency and what they rest on.
- **Ground-truth oracle** — what the test actually compares against. **Binding** = asserted (the
  test fails on a miss). **Reported** = written to the experiment scorecard with `binding=False`
  or printed, never asserted. A row that says neither "Binding" nor "Reported" asserts every
  comparison it lists (for `pgen`-based unit tests, every C++ check fails the test).
- **Citation** — the published reference or canonical method; closed-form oracles cite the solution itself.
- **Method anchor** — for Layer-2 rows, the Layer-1 test(s) that establish the underlying
  method's correctness, and a `TODO` where grounding is still open. Layer-1 rows are their own
  anchor (`self`).

Most Layer-1 tests *also* keep a `harness.verify` baseline as a regression guard; that does not change
their layer — the binding assertion is the independent oracle.

**Source of truth and enforcement.** Each row must agree with the `Oracle:` line of its test
module's docstring (ADR-0008 docstring convention). The style gate
(`tst/test_suite/style/test_verification_index.py`, run by `run_test_suite.py --style`) fails
when a test file in the three directories below has no parseable `Oracle:` line, has no row or
more than one row here, when a row's Layer / Oracle type differ from the docstring, or when a row
names a file that does not exist. The checker is `tst/test_suite/style/verification_index.py`.

**Scope.** This index covers the HED verification + unit tests in
`tst/test_suite/{verification,unit_tests,cylindrical}/`. AthenaK's upstream astrophysical regression
tiers (`nr/`, `sr/`, `gr/`, `z4c/`, `dyngrmhd/`, `rad/`, `ion-neutral/`, `sbox/`) are out of scope —
they validate the unmodified astro solvers against AthenaK's own published test problems.

---

## Hydrodynamics

Directories: `cylindrical/`, `verification/`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_verify_cyl_sod_cpu.py` | 1 | analytic | Exact Sod Riemann solution at t=0.2 (radial run at large r, geometric source ≪ discretization error); binding: L1 error within tolerance | Toro 2009; Sod 1978 | self |
| `test_verify_cyl_mignone_cpu.py` | 1 | analytic | Closed-form geometric-dilution solution ρ(r,t)=(r₀/r)ρ₀(r₀), r₀=r−vt; binding: PLM 2nd-order convergence (L1 ~ N⁻²) | closed form; cf. Mignone 2014 cyl advection | self |
| `test_cyl_equilibrium_cpu.py` | 1 | analytic | Uniform static medium is an exact cylindrical equilibrium (geometric source cancels the flux divergence); binding: max\|v_r\|, max\|v_φ\| < 1e-10, ρ and e unchanged to 1e-12. No baseline | closed form (steady state) | self |
| `test_verify_cyl_blast_cpu.py` | 1 | analytic | Circular symmetry of the self-similar blast front on a misaligned (r,φ) grid; binding: azimuthal distortion (r_max−r_min)/r_ave < tol; baseline is a regression guard | Sedov 1959, Taylor 1950; Londrillo & Del Zanna 2000, Stone et al. 2008 | self |
| `test_verify_sod_cpu.py` | 1 | analytic | Exact Sod Riemann solution at t=0.25 (planar); binding: relative L1 (density+pressure) within tolerance, Linf bounded by ~1-cell contact/shock smearing | Toro 2009; Sod 1978 | self |

## Magnetohydrodynamics

Directories: `cylindrical/`, `verification/`, `unit_tests/`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_verify_cyl_lwave_cpu.py` | 1 | analytic | Fast-magnetosonic linear wave on a div-free B_z equilibrium; binding: 2nd-order convergence (L1 ratio → ¼ per doubling) | closed form; Stone et al. 2008 (convergence) | self |
| `test_verify_cyl_zpinch_cpu.py` | 1 | analytic | Gaussian-current Z-pinch magnetohydrostatic equilibrium with closed-form p(r) balancing the hoop stress; binding: max\|v_r\| at truncation | closed form; Freidberg 2014 | self |
| `test_verify_cyl_bphi_diffuse_cpu.py` | 1 | analytic | Bessel-J₁ resistive eigenmode B_φ(r,t)=A·J₁(kr)·exp(−η k² t); binding: decay-rate residual | closed form; Abramowitz & Stegun 1972 | self |
| `test_verify_resistive_decay_cpu.py` | 1 | analytic | Transverse Fourier mode B_y=b₀ sin(kx)·exp(−η k² t) with analytic Spitzer η(ρ,T_e); binding: measured vs analytic decay rate | closed form; Spitzer 1962, Braginskii 1965 | self |
| `test_verify_nernst_advection_cpu.py` | 1 | analytic | **RED-FIRST, `xfail(strict=True)`** until the Nernst operator lands (#238, ADR-0017 Proposed). Passive B_z bump on a T_e ramp translates rigidly at the Braginskii Nernst velocity v_N; centroid displacement vs v_N·t | closed form (rigid advection); Braginskii 1965, Haines 1986, Nishiguchi 1984; arXiv:2504.10760 §2.1.2 | self |
| `test_unit_nernst_operator_cpu.py` | 1 | literature | **RED-FIRST, `xfail(strict=True)`** (#238, ADR-0017). Nernst coefficient β∧(x)/x reproduces the Braginskii Z=1 limits and rolls off monotonically | Braginskii 1965; Haines 1986 | self |
| `test_unit_cyl_mhd_ct_divb_cpu.py` | 1 | analytic | Cylindrical CT curl identity div(curl E)=0; binding: div(B)=0 to machine precision | closed form (CT identity) | self |
| `test_verify_cyl_field_loop_cpu.py` | 2 | self-snapshot | Binding: max\|div(B)\| < 1e-10 (initial + advected; a conserved-quantity identity) **and** the azimuthally-averaged \|B\|_rms(r) `harness.verify` baseline (no closed form for the diffusing loop) | Gardiner & Stone 2005 (field-loop advection test) | `test_unit_cyl_mhd_ct_divb_cpu.py` (div(B)=0) |
| `test_verify_cyl_field_loop_amr_cpu.py` | 1 | analytic | Cylindrical Balsara divergence-preserving prolongation across a refinement boundary; binding: max\|div(B)\| < 1e-10 after the fine block appears | Balsara 2001; Toth & Roe 2002; ADR-0004 | self |
| `test_unit_rz_prolong_divb_cpu.py` | 1 | analytic | 2D axisymmetric (r,z) divergence-preserving prolongation on one coarse cell, incl. a cell on the r=0 axis (#247, ADR-0016); binding: every fine cell div(B)=0 (< 1e-14) for arbitrary div-free outer fluxes, shared faces untouched, B_z=const and B_r=c/r reproduced exactly, the shared x3-face split conserves the annular flux | closed form (FV divergence identity); Balsara 2001; Toth & Roe 2002 | self |
| `test_verify_cyl_rz_amr_cpu.py` | 1 | analytic | (r,z) AMR (#247): a fine block is created during the run and the loop crosses the fine/coarse boundary, with a radial density gradient, radial flow and rotation (B_phi grows) so the r-weights matter (plain x3 flux average: mass drift 1.2e-6); binding: refinement happened, max\|div(B)\| < 1e-10 every row, mass conserved to < 1e-12 across refinement | Balsara 2001; Toth & Roe 2002; ADR-0016 | `test_unit_rz_prolong_divb_cpu.py` |
| `test_verify_cyl_rz_amr_mpicpu.py` | 1 | analytic | Same deck and assertions as `test_verify_cyl_rz_amr_cpu.py` on 4 MPI ranks (refined and coarse blocks on different ranks) | Balsara 2001; Toth & Roe 2002; ADR-0016 | `test_unit_rz_prolong_divb_cpu.py` |
| `test_verify_cyl_rz_cpu.py` | 1 | analytic | Native 2D (r,z) mode (#246, ADR-0016): (r,z) field loop from A_φ advected axially in a closed domain reaching the axis; binding: max\|div(B)\| < 1e-10 every row and mass Σρ·V_cyl conserved to < 1e-12 | Gardiner & Stone 2005; ADR-0016 | `test_unit_cyl_mhd_ct_divb_cpu.py` |
| `test_verify_maglif_rz_wedge_cpu.py` | 2 | self-consistency | Premagnetized seeded liner (ideal EOS) on the native (r,z) mesh vs the nx2=4 full-circle φ-wedge at the same fixed step (#246); every field component evolves and the 2×2 MeshBlocks put block faces in r and z. Binding: wedge φ-independent, every primitive field equal to < 1e-10 (relative) at every snapshot, div(B) < 1e-10 in both runs | — | `test_verify_cyl_rz_cpu.py` |
| `test_unit_resb_divb_couple_cpu.py` | 1 | analytic | resb B_φ write-back onto b0.x2f with a φ-structured `bphi`; binding: cylindrical FV div(B) < 1e-10 after the write and every face equals the φ-uniform target (#192) | closed form (FV divergence identity) | self |
| `test_unit_resb_energy_deposit_cpu.py` | 1 | analytic | resb write-back energy budget (#193); binding: deposit ON ⇒ ΔE_tot=0 and ΔE_ele=ΔE_field, ions unchanged; deposit OFF ⇒ ΔE_tot=−ΔE_field | closed form (energy identities) | self |
| `test_unit_resb_ohmic_split_cpu.py` | 1 | analytic | resb local Ohmic heat (#280, `mhd/resb_heat_face_split`): one real coupled resb super-step (`MHD::ResbSuperstep`) on B=J1(k1 r)−0.6 J1(k2 r), B(R)=0; the electron heat per cell vs the closed-form ∫η J_z² dt of the Bessel-mode solution, J_z=k1 J0(k1r)e1−a k2 J0(k2r)e2 (scipy, in the test). Binding: relative L1 error converges in space (64/128/256 at dt=0.125, ratio >2.5 per halving, observed 3.1–3.7) and in the super-step (dt=2/0.5/0.125 at 256 zones, ratio >4 per quartering, observed 6–9), for the constant-η FV form and the variable-η curl form; q ≥ 0; FV closure Σ V(ΔE_B+q)=0 (1e-12); RED: the #193 deposit ½(b_old²−b_new²) has L1 error 1.4 (it follows J1², not J0²) and is negative where \|B\| grows. Stiff legs, a bump inside a resistive shell (η×1e3 on 0.45≤r<0.7, super-steps of 650–65,000 shell cell diffusion times): q ≥ 0 after the conservative repair and Σ V(ΔE_B+q)=0 to 1e-12; locality: the heat profile is closer (r-weighted L1) to a time-resolved run of the same interval (steps of 1e-3) than the same total spread uniformly over the shell and than the #193 deposit (observed 0.13/0.19 vs 0.70/0.68 and 2.3/1.8); `resb_heat_face_split=false` keeps the #193 deposit | closed form (Bessel eigenmodes; Poynting theorem); Jackson 3rd ed. §3.7, §6.7; A&S Table 9.5 | self |
| `test_unit_resb_ohmic_split_mpicpu.py` | 1 | analytic | resb local Ohmic heat (#280) over MPI: the stiff resistive-shell leg (dt=0.5, repair active) on 4 radial MeshBlocks, 1 and 4 ranks; global Σ V(ΔE_B+q)=0 (1e-12) and q ≥ 0 reduced over ranks; the 4-rank heat profile equals the 1-rank profile to 1e-12 | closed form (Poynting theorem); Jackson 3rd ed. §6.7 | self |

## Radiation — flux-limited diffusion and matter coupling

Directories: `verification/`, `unit_tests/`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_verify_marshak_fld_cpu.py` | 1 | analytic | erfc Marshak wave E_r(x,t) with equilibrium diffusion D=c/(3χ); binding: L1/Linf vs closed form | Marshak 1958, Zel'dovich & Raizer 1967; arXiv:2504.10760 | self |
| `test_verify_multigroup_fld_cpu.py` | 1 | analytic | Per-group erfc Marshak wave with D_g=c/(3χ_g) from tabulated Rosseland opacity; binding: per-group L1/Linf + group ordering | Marshak 1958, Zel'dovich & Raizer 1967 | self |
| `test_verify_rad_equilibration_cpu.py` | 1 | analytic | Binding: RK4 reference of the coupled grey ODE (rtol 0.08); equilibrium a·T⁴+c_v·T = E_r⁰+e⁰; E_r+e_mat conserved to 1e-9; erfc Marshak front (L1 < 1e-2, Linf < 2e-2 of contrast) with local a·T⁴=E_r to 1e-3. Baselines are regression guards | closed form + RK4; Marshak 1958 | self |
| `test_verify_multigroup_rad_hydro_cpu.py` | 1 | analytic | Binding: RK4 reference of the multigroup ODE (rtol 0.08); Planck-spectrum equilibrium E_g=a·T_eq⁴[F(x_{g+1})−F(x_g)] with F from an independent quadrature; energy conserved to 1e-9; local Planck lock in the Marshak front to 5e-3. Baselines are regression guards | closed form (Planck spectrum) + RK4 | self |
| `test_verify_multigroup_lf_convergence_cpu.py` | 1 | analytic | Multigroup LF streaming-dissipation convergence (#221). Binding analytic oracle: healthy LF-on legs stay within 5e-3 of the analytic Planck lock. Also binding, self-consistency (AthenaK vs AthenaK on finer grids, no external reference): LF-on/LF-off deviation falls with refinement; LF-on Richardson decrements fall with observed order > 0.4; knob shift > 1e-2 at the committed deck. These rest on nothing but the measured grid sequence. #255: the 4096-cell LF-on leg at the committed n_super=40 (and 80) is healthy, holds the 5e-3 Planck lock, and its E_g2 window-L1 distance to the n_super=320 leg shrinks from n_super=40 to 80 (health-plus-ordering check, measured ratio 1.36; no order asserted, since every dt_super is far above the thermalisation time 1/(c chi_P) and the Strang 1968 first-order rate is asymptotic for dt -> 0). Since the #255 guard the LF-off legs are healthy too, so AC-3 takes branch (a) (Planck-lock dev 9.47e-5 LF-on vs 9.52e-5 LF-off; LF need re-assessed in #344). n_super=320 is not dt-converged (E_g2 window L1 1.6e-1 vs an independent MOL solution at 1024 cells, #256) | closed form (Planck spectrum); Strang, SIAM J. Numer. Anal. 5, 506 (1968) | self |
| `test_verify_ohmic_2t_chain_cpu.py` | 1 | analytic | Binding: RK4 reference of the Ohmic → electron → radiation ODE (rtol 0.08); e_ion constant and closed-system energy conserved to 1e-9. Baseline is a regression guard | closed form (RK4 ODE reference) | self |
| `test_unit_fld_grey_operator_cpu.py` | 1 | analytic | Larsen limiter limits (λ(0)=⅓, free-streaming cap, monotonicity); discrete eigenvalue with D=c/(3χ); conservation | closed form; Larsen limiter | self |
| `test_unit_fld_multigroup_operator_cpu.py` | 1 | analytic | Per-group Larsen limiter + per-group eigenvalue λ_g with D_g=c/(3χ_g); conservation | closed form (per-group) | self |
| `test_unit_fld_cyl_phi_metric_cpu.py` | 1 | analytic | Discrete azimuthal diffusion eigenvalue M(E)=−(2D/(r dφ)²)(1−cos(m dφ))·a·cos(mφ), D=c/(3χ), for grey (guard) and multigroup (the #215 fix) on a cylindrical mesh | closed form (azimuthal eigenmode) | self |
| `test_unit_fld_grey_local_chi_cpu.py` | 2 | self-consistency | Per-cell χ field (#204). Binding: uniform local χ reproduces the scalar-constant operator (AthenaK vs AthenaK); sign + ≥1e3× ordering of the interface drain and dt tightening for a thick\|thin two-zone χ. No reference value | — | `test_unit_fld_grey_operator_cpu.py`; TODO: a closed-form two-zone oracle |
| `test_unit_fld_local_opacity_refresh_cpu.py` | 2 | self-consistency | Per-cell grey χ(ρ,T_e) refresh on the real Al table (#204). Binding: refreshed χ equals the same chain recomputed through AthenaK's public lookups (1e-12); liner/gap ≥1e3× ordering; liner χ in a physical band; temperature liveness; floor | — | `test_unit_grey_opacity_mean_cpu.py`, `test_unit_ionmix_cn4_opacity_cpu.py`; TODO: an independent χ(ρ,T_e) value from the python cn4 decode |
| `test_unit_fld_opacity_local_wiring_cpu.py` | 2 | self-consistency | `<mhd> fld_opacity_local` production wiring (#204). Binding: flags set, χ field allocated and registered, χ > 0, liner χ ≥ 1e3× gap χ (ghosts included). #279: on 4 MeshBlocks (1 rank, and 2 MPI ranks) with stale u0 ghosts, every internal ghost χ equals χ of the true state (the neighbour's value, via the χ ghost exchange). No reference value; the χ values are covered by the Layer-2 `test_unit_fld_local_opacity_refresh_cpu.py` | — | `test_unit_grey_opacity_mean_cpu.py`, `test_unit_ionmix_cn4_opacity_cpu.py`; TODO: an independent χ(ρ,T_e) value, as for the refresh test |
| `test_unit_fld_opacity_local_wiring_mpicpu.py` | 2 | self-consistency | Check (e) of the wiring test over 2 MPI ranks (#279); see the `_cpu` row | fresh evaluation on the true state | self |
| `test_unit_mrad_opacity_local_wiring_cpu.py` | 1 | analytic | One production MatterRadCouplingHalf step equals the closed-form backward-Euler coupling kernel evaluated with the recomputed local χ_a chain; vacuum exchange suppressed ≥100× vs liner | closed form (backward-Euler quartic, #23) | self |
| `test_unit_mgfld_local_chi_cpu.py` | 1 | analytic | Multigroup FLD per-cell per-group χ_g(ρ,T_e) (`mhd/mgfld_opacity_local`, #217): on the real Al IONMIX cn4 table every refreshed χ_g equals the table lookup chain evaluated independently (T_e closure → κ_R,g(ρ,T_e) → κρL) and a liner\|gap state gives the gap ≥1e3× lower χ_g in every group (the frozen background scalar over-states it >10×); at a thick\|thin interface the face flux equals the closed-form Larsen flux with the HARMONIC face χ (vents ≥0.25 cE vs the all-thick diffusive trickle ≤1e-4 cE); a uniform per-cell field reproduces the frozen operator's M(u) and stability dt; a uniform state at (ρ_bg, T_bg) refreshes to the frozen χ_g in the same code units; on 4 MeshBlocks (1 rank, and 2 MPI ranks) with stale u0 ghosts, every internal ghost χ_g equals χ_g of the true state (the neighbour's value). (F) with `mgfld_opacity_cn4` the #230 coupling χ_P,g = ρ_bg κ_P,g L is in 1/code-length. | closed form (Larsen limiter, Olson, Auer & Hall 2000); IONMIX table (MacFarlane 1989) | self |
| `test_unit_mgfld_local_chi_mpicpu.py` | 2 | self-consistency | Battery E over 2 MPI ranks: every in-domain ghost χ_g equals χ_g of the true state after the exchange | fresh evaluation on the true state | `test_unit_mgfld_local_chi_cpu.py` (closed-form face flux) |
| `test_unit_matter_radiation_coupling_cpu.py` | 1 | analytic | Point-implicit grey coupling: relaxation to a·T⁴=E_r, exact E_r+e_mat conservation, unconditional stability for stiff absorption | closed form (equilibrium + conservation) | self |
| `test_unit_multigroup_coupling_cpu.py` | 1 | analytic | Independent host-quadrature Planck fraction F(x); Planck-spectrum equilibrium; exact conservation; grey limit | closed form (Planck fraction) | self |
| `test_unit_grey_opacity_mean_cpu.py` | 1 | analytic | Grey mean of a synthetic power-law IONMIX fixture vs an independent host Simpson quadrature; bounds; cold/hot limits; exact ρ^0.6 scaling; monotone weighting | closed form + independent quadrature | self |
| `test_unit_ionmix_opacity_cpu.py` | 1 | analytic | IONMIX multigroup opacity reader on a synthetic power-law table: group structure, per-group reproduction, (ρ,T_e) bilinear interpolation, edge clamping | closed form (synthetic table) | self |
| `test_unit_ionmix_cn4_opacity_cpu.py` | 1 | other-code | Real FLASH IONMIX cn4 tables (Al/Be/D): per-group raw-load reproduction vs an independent Python decode of the cn4 bytes (`ionmix_cn4_decode`, opacplot2 format); ascending bounds, positivity, clamping | FLASH IONMIX / opacplot2 cn4 format | self |

## Thermal transport, resistivity, and equation of state

Directories: `unit_tests/`, `cylindrical/`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_unit_braginskii_transport_cpu.py` | 1 | literature | Braginskii reference coefficients (collision times, parallel κ/η, Spitzer resistivity); unmagnetized & strongly-magnetized limits; Bohm term #277: opt-in α₀(Z) equals Braginskii (1965) Table 2 at Z=1,2,3,4,∞ and decreases between nodes. #311: opt-in Z-dependent electron coefficients (γ₀, γ₀′, γ₁′, δ₀, δ₁, α₁′) equal Table II at Z=1,2,3,4,∞; κ⊥,e(x=0)=κ∥,e and η⊥(x=0)=α₀(Z) η₀; strong-field asymptotes γ₁′/x², 1−α₁′/x² | Braginskii 1965; Spitzer 1962; Hunana et al. 2022 (Table II re-derived) | self |
| `test_unit_aniso_conduction_cpu.py` | 1 | literature | Field-aligned heat-flux projection (κ∥≫κ⊥); Parrish–Stone ring; Sharma–Hammett monotonicity; Larsen free-streaming cap | Parrish & Stone 2005; Sharma & Hammett 2007 | self |
| `test_unit_acond_ele_energy_cpu.py` | 1 | analytic | Two-temperature anisotropic conduction (`mhd/acond_ele_energy`, #232): electrons conduct on ∇T_e with κ_e(T_e) into e_ele and E, ions on ∇T_i with κ_i(T_i) into E only. Cosine T_e / T_i modes along B (κ∥,s) and across B (κ⊥,s) decay as exp(λ_s t), λ_s=−(2D_s/dx²)(1−cos(π/N)), D_s=κ_s(T_s0)/(de_s/dT_s), κ_s built in the test from the braginskii primitives, Z=1 and Z=3; the other species stays put; κ_e+κ_i equals the single-T κ. Self-consistency asserts: 2D oblique Σe_ele, Σe_ion conserved with T_e, T_i maximum principles; tabulated Δe_ele=ΔE with T_i fixed (stable at c_v,e(γ−1)≪1); gate off e_ele unchanged. #281: the volume-weighted Σe_ele, Σe_ion are also conserved under static SMR and in cylindrical (r,φ) coordinates; with the Larsen cap on, the cap cuts the electron heat moved below half of the uncapped run while the shared speed moves the ion heat by <1%, and `acond_vfs_ion` caps the ions without changing e_ele. #311 legs (`acond_braginskii_z`, Z=3): mode and perp decay against κ_e built from Braginskii Table II rows typed in the test | closed form (linearised diffusion eigenmode); Braginskii 1965 | self |
| `test_unit_acond_ele_energy_mpicpu.py` | 1 | analytic | Two-temperature conduction (#232/#281), 2D oblique leg over 4 MPI ranks: volume-weighted Σe_ele, Σe_ion conserved and T_e, T_i maximum principles, with sums and extrema reduced over ranks; the hot spots sit inside one rank's block, so the leg needs the global explicit-dt reduction in `parabolic::OperatorSplitStep` (equal RKL2 stage counts on every rank) | closed form (conservation, maximum principle) | self |
| `test_unit_mrad_ele_energy_cpu.py` | 1 | analytic | Grey matter-radiation exchange with the electrons (`mhd/mrad_ele_energy`, #233). One production `MatterRadCouplingHalf` step on a row of cells: per cell d(E_r)=X, d(e_ele)=d(E)=−X, e_ion unchanged, E_gas+E_rad conserved, where X solves the backward-Euler balance e_e(T)−e_ele=−X, X=β/(1+β)(aT⁴−E_r), β=(dt/2)cχ_a: ideal EOS (e_ele=c_vT) by an independent Newton iteration (the code uses the closed-form quartic root); tabulated_3t Al on the table's own ρe_e(ρ,T) by plain bisection (the code uses safeguarded Newton), with the new e_ele on the table at the solved T. Stiff leg (c_v,eT_e/e_ele≈2.7, where a linearised update would go negative): e_ele stays positive. Floor leg: a cell at the table floor still absorbs. Self-consistency asserts: gate off bit-identical to the legacy e_gas exchange; real Strang driver (ideal and tabulated) conserves e_ele+E_r per cell with e_ion fixed | closed form (backward-Euler quartic; Bowers & Wilson 1991) | self |
| `test_unit_mgfld_coupling_cpu.py` | 1 | analytic | Multigroup matter-radiation coupling in the MHD driver (`mhd/mgfld_coupling`, #230). Uniform box through the real Strang driver: (relax) T and every group E_g against an RK4 integration of dE_g/dt=cχ_P,g(B_g(T)−E_g), de/dt=−Σ_g dE_g/dt, with the group Planck slices from Simpson quadrature over each band in the test (the code uses series) and χ_P,g read from the opacity table in the test, T(e) from e=c_vT or bisection on the table's ρe_e(ρ,T) (per-group rtol 2e-3): electrons heated by group-0 radiation, electrons cooling into cold radiation, the 1T gas target, tabulated Al electrons. (lock) after many relaxation times every E_g equals aT_eq⁴[F_{g+1}−F_g] at the T_eq solved from energy conservation (ideal and tabulated, 1e-6). (step) one driver step at β_g~1 equals two backward-Euler half steps of dt/2 solved in the test by bisection (1e-9). (edge) one half step at the table floor: no-op without radiation, emission capped at the floor energy, absorption matching a bisection oracle; at the ceiling: absorption capped at the ceiling energy with every group taking the same share; E_g≥0. Every driver leg: Σ_gE_g+E conserved per cell (<1e-9), the untouched species energy unchanged. Self-consistency asserts: gate off bit-identical. RED with the task body removed: relax fails (E_g never changes) | closed form (Planck integral; backward-Euler group balance) + RK4 | self |
| `test_unit_ei_equil_cpu.py` | 1 | analytic | Electron-ion temperature equilibration as a driver source (`mhd/eiq_coupling`, #234): point-implicit Spitzer exchange Q=3(m_e/m_i)n_e k_B(T_e−T_i)/τ_e moving energy between e_ele and e_ion with E unchanged. Real driver (Strang and Lie), uniform hydrogen box, T_e=2T_i, ~one equilibration time: T_e, T_i match an RK4 integration of dT_e/dt=−ν(T_e−T_i), dT_i/dt=νZ(T_e−T_i), ν=2(m_e/m_i)/τ_e with the NRL closed-form τ_e and the deck's state as literals (0.4% Strang, 0.7% Lie); the same with uniform v and B (B²/2≈10 e_int), so e_ion=E−KE−ME−e_ele is exercised. Tabulated Al at keV: T_e−T_i vs a device RK4 with the table's c_v,s and Z̄, fixed lnΛ and the oracle's own Lee-More lnΛ (0.3%, rtol 5e-3). Lee-More Coulomb log vs independent Python reference values (three branches). Self-consistency asserts: one stiff solid-Al step lands on the common T* (an uncapped step undershoots); E unchanged; gate off e_ele unchanged | closed form (NRL Formulary τ_e; Braginskii 1965) + RK4; Lee & More 1984 | self |
| `test_unit_variable_resistivity_cpu.py` | 1 | analytic | Spitzer/Braginskii η composition: T⁻¹·⁵ scaling, η⊥≥η∥, code↔SI conversion, vacuum floor; #311: opt-in Z=3 (`resist_braginskii_z`) η∥ and η⊥ equal Braginskii Table II rows typed in the test | Spitzer 1962; Braginskii 1965 | self |
| `test_unit_resb_eta_local_cpu.py` | 1 | analytic | Per-cell resb magnetic diffusivity η(ρ,T_e) (`mhd/resb_eta_local`, #207) on the real Al IONMIX table: hot dilute plasma equals NRL Spitzer η∥=5.2e-5 Z lnΛ T^-1.5 Ω m (3 %); a uniform state at the SI-calibration node reproduces the calibrated constant (1e-6); the shocked-liner state (2.7 g/cc, 1 eV) equals the Lee-More minimum-mean-free-path closed form α₀m_e v_e/(n_e e² R₀) (~1e-6 Ω m, ≥1e2× below raw Spitzer); the solid branch follows η_melt T/T_melt; vacuum floor; the production refresh fills η_resb; the harmonic face mean reproduces the exact two-layer steady state (continuous E=ηJ) to round-off where the arithmetic mean does not #277 (H): with `resb_eta_alpha0_z` the hot dilute η(Z=3) scales by 0.3965/0.5129; the solid branch and the Lee-More saturated value are unchanged; (B) holds with α₀(Z) on in both paths; (F) the knob follows `si_calib_alpha0_z` from the deck. | NRL Plasma Formulary; Braginskii 1965; Lee & More 1984 | self |
| `test_unit_resb_curl_form_cpu.py` | 1 | analytic | Cylindrical resb operator in variable-η mode (#207) is the full curl-curl form ∂B_φ/∂t = ∂_r[η (1/r)∂_r(rB_φ)]: a current-free B=c/r stays fixed under an exp(3r)×1e3-step η (round-off; the constant-η form is O(1) wrong, RED); B=r with uniform η gives 0 incl. the axis cell; η=η₀r, B=r² gives 6η₀r; discrete energy law Σ r B M(B) = −Σ η_f r_f J_f² (1e-12); λ_max·dt_exp ≤ 2 for a 1e3 η contrast | Faraday + Ohm (Jackson); summation by parts | self |
| `test_unit_parabolic_conduction_cpu.py` | 1 | analytic | Cosine diffusion eigenmode: action λ(E−E₀), exp(λt) decay, 2nd-order temporal convergence, energy conservation, stability at 256·dt_exp. Cylindrical legs (#284): (r,φ) annulus cos(nφ) mode is an exact discrete eigenvector (action to 1e-10, arc-width dt binding, STS at 64·dt_exp bounded and ∫r E conserved); radial disk J0(kr) Bessel mode (insulated wall) action pointwise and Rayleigh quotient = −Dk² to O((k dr)²), STS decay to 2e-3, ∫r dr E conserved to 1e-12. #294: the same annulus mode through the UNSPLIT explicit `Conduction` (default path): its φ face flux divided by r dφ gives the closed-form tendency to 1e-10 (was r× too large), zero radial flux, and the explicit dt uses the arc width; the tdep_conductivity path's φ flux scales as 1/r; explicit viscosity and Ohmic resistivity (Cartesian-only stencils) are refused in cylindrical | closed form; Bessel J0 eigenmode (series in the test); Meyer, Balsara & Aslam 2014 | self |
| `test_unit_split_restart_cpu.py` | 2 | self-consistency | Restart round trip of the operator-split radiation energies (#287): MHD + grey and multigroup FLD driver run restarted at cycle 10 ends bitwise equal (∑erad, ∑erad_mg, ∑E, time, cycle) to the uninterrupted 20-cycle run, and its cycle-20 restart data is byte-identical; grey-only and multigroup-only legs too | identity (restarted run == uninterrupted run) | `test_unit_fld_grey_operator_cpu.py`, `test_unit_fld_multigroup_operator_cpu.py` |
| `test_unit_operator_si_calibration_cpu.py` | 1 | literature | SI operator calibration (#184): Spitzer–Braginskii η∥ = NRL 5.2e-5·Z·lnΛ·T_e^-3/2 Ω·m; κ∥e = 3.16 n_e k_B² T_e τ_e/m_e; opacity coefficient = real Al cn4 node in code units; placeholders grossly inconsistent #277: with `si_calib_alpha0_z` the calibrated resb_eta(Z=3) scales by 0.3965/0.5129. | NRL Plasma Formulary; Spitzer & Härm 1953; Braginskii 1965 | self |
| `test_unit_eos_table_3t_cpu.py` | 1 | analytic | Synthetic ideal-gas 3T table: analytic e/p/c_v/Z̄ under log-log bilinear, T→e→T round trip, monotone inversion | closed form (ideal-gas table) | self |
| `test_unit_ionmix_eos_cpu.py` | 1 | analytic | IONMIX 3T EOS reader on a synthetic table: per-species e/p/c_v/Z̄, bilinear, e→T inversion, clamping; 1T-only rejected | closed form (synthetic table) | self |
| `test_unit_ionmix_cn4_eos_cpu.py` | 1 | other-code | Real FLASH IONMIX cn4 tables (Al/Be/D): per-species raw-load reproduction vs an independent Python decode of the cn4 bytes; Z̄∈[0,Z], e(T) monotone, round trip, clamping | FLASH IONMIX / opacplot2 cn4 format | self |
| `test_unit_ionmix_cn4_units_cpu.py` | 1 | analytic | Absolute dimensional scale of the cn4 EOS ingestion (J→erg, #209/#210) at the node ρ=4.4804 g/cc, T=1 keV: (A) p_ion = ideal n_i k_B T from CODATA constants (rtol 2e-4); (B) p_ion, p_ele, e_ele, e_ion, c_v,ele = raw records ×1e7 → code units (values from an independent python decode; rtol 1e-9). Type is `analytic` because (A) is the independent anchor; (B) alone would be `other-code`, like the cn4 EOS/opacity rows | closed form (ideal gas, CODATA); cn4 format | self |
| `test_unit_eos_deg_floor_cpu.py` | 1 | analytic | Fermi degeneracy-pressure floor (#209): K=(2/5)(ħ²/2m_e)(3π²)^(2/3)(Z*ρ_u/m_ion)^(5/3)/(ρ_u v_u²) and P=K(ρ^(5/3)−ρ₀^(5/3)), hard-coded from CODATA outside the implementation (K=5.0029e-5; P(23/46/164 code)=9.256e-3/2.950e-2/2.458e-1); exact zero at/below solid; ρ^5/3 ratio 3.1866; floor-dominated cold closure; hot state and T_e inversion unchanged | closed form (zero-T Fermi gas, CODATA) | self |
| `test_unit_eos_deg_floor_wiring_cpu.py` | 1 | analytic | `<mhd> eos_deg_zstar` wiring (#209): both table copies carry the floor; K and floor(23 code) equal the same hard-coded CODATA values; floor(ρ₀)=0 | closed form (zero-T Fermi gas, CODATA) | self |
| `test_unit_sesame_eos_cpu.py` | 1 | analytic | SESAME reader (304/305/601) on a synthetic table: (ρ,T) laws, e→T inversion, c_v derivation; 1T-only rejected | closed form (synthetic table) | self |
| `test_unit_cons_to_prim_2t_cpu.py` | 1 | analytic | Tabulated 2T EOS inversion (e→T) + pressure composition; clamping; ideal-gas limit | closed form | self |
| `test_unit_tabulated_mhd_c2p_cpu.py` | 1 | analytic | Round trip on the real Al table: e seeded from known (ρ,T_e,T_i) inverts back to the same temperatures; cons→prim→cons conserves energy exactly | closed form (round trip) | self |
| `test_unit_three_temp_cpu.py` | 1 | analytic | 3T energy identities: e_tot conservation, PdV split by pressure fraction, shock dissipation to ions, 1T recovery | closed form (energy identities) | self |
| `test_unit_ele_pdv_cpu.py` | 1 | analytic | Gated electron PdV source (#231): gate ON ⇒ e_ele/ρ follows the adiabat s₀(ρ/ρ₀)^(γ−1), energy conserved; gate OFF ⇒ e_ele/ρ constant; cylindrical stencil gives exactly 2a·p_ele·dt for v_r=−ar; tabulated p_ele at cached T_e | closed form (adiabat, cylindrical divergence) | self |
| `test_unit_hed_preheat_cpu.py` | 1 | analytic | Constant-rate laser preheat deposition (#235, B5/B6): deposited energy = q·Δt_win·(overlap volume) for a non-cell-aligned radius, an axially-resolved wedge and SI (kJ/cm/ns) input; closed-box total energy rises by exactly the tally; uniform heating gives every cell the analytic e_int (temperature) and e_ele share; ∫e_ele rises by f_ele·tally (ideal and tabulated_3t) | closed form (deposition integrals, energy identity); arXiv:2504.10760 §2.1.3 | self |
| `test_unit_hed_burn_cpu.py` | 1 | analytic | Thermonuclear burn source (#239, B5/B6): Bosch-Hale <σv> (DT, DDn, DDp) vs the published table (UWFDM-1268 Tab. 6, 0.5%) and NRL formulary (30%); 0-D burn of DT, DD on the ideal 3T track (f_ele), a fuel tracer and a D-rich mix: yield, ndot, deposited energy and the Eq.-24 burn-weighted T_i, p, ρ match an independent RK4 ODE to 2e-3 with first-order convergence in dt; closed-box energy rises by exactly the deposit; tabulated_3t (IONMIX D) yield = n²/2<σv>(5 keV)Vt; isobaric radial profile on 4 MeshBlocks: yield and Eq.-24 averages vs cell quadrature; the oracle's own Bosch-Hale checked against the table | Bosch & Hale, Nucl. Fusion 32, 611 (1992); UWFDM-1268; NRL Plasma Formulary; independent 0-D ODE; arXiv:2504.10760 §2.1.1, Eq. 24 | self |
| `test_unit_hed_burn_mpicpu.py` | 1 | analytic | Burn history on 4 MPI ranks (#239): isobaric radial-profile leg, the MPI_Allreduce'd yield and Eq.-24 burn-weighted T_i, p, ρ match the cell quadrature | independent Bosch-Hale transcription + cell quadrature | self |
| `test_verify_maglif_burn_hist_cpu.py` | 1 | analytic | maglif pgen with `<burn>` (#239): the burn history columns follow R_fuel/BR, and early in the run ndot and yield/t match n_D n_T <σv>(5 keV) V_fuel (5%), burn-weighted T_i and ρ are the fuel's (2%) | independent Bosch-Hale transcription (table-checked) + fuel volume | self |
| `test_unit_hed_alpha_cpu.py` | 1 | analytic | Alpha-particle energy transport (#240, B6 alpha-on): RKL2 diffusion of a one-variable E_α copy + exact exponential deposition. Cartesian cos mode: exact mean decay, mode decay vs the discrete-Laplacian eigenvalue (1e-4) and continuum (2e-3), plasma gain = deposited integral, 4-block = 1-block; 2-D cos mode along x2; cylindrical J0(j₁₁r/R) mode: exact volume-mean decay, 2nd-order convergence; f_ele electron share; Spitzer energy-loss rate 2/τ_s vs Stix's numeric law; default τ/D models on a cos mode (D = v_α²τ_s/3); a stiff no-op diffusion leaves the gas bit-identical; DT burn→E_α with τ→0 reproduces the burn ODE; the flux limiter keeps the front behind x₀+v_α t; Σ(IEN+E_α) conserved | manufactured eigenmodes of ∂E/∂t = D∇²E − E/τ; Stix (1972)/NRL fast-ion slowing-down; independent 0-D burn ODE; arXiv:2504.10760 §2.1.1 | self |
| `test_unit_hed_alpha_mpicpu.py` | 1 | analytic | Burn + alpha on 4 MPI ranks (#239/#240): cross-rank RKL2 exchange keeps the global E_α history on the exact mean decay (1e-12) and the global cos-mode amplitude on the discrete-eigenvalue decay (1e-4); MPI_Allreduce'd yield and burn-weighted T_i match the burn ODE | exact mode decay; independent 0-D burn ODE | self |
| `test_unit_maglif_eos_aware_operators_cpu.py` | 1 | analytic | EOS-aware closures (#183): conduction T recovery returns the node temperature each cell was filled at (1e-9) and equals the table closure T_e (1e-12); ideal-γ recovery must differ > 50%. c_v check (positive, not the constant) is qualitative | closed form (round trip) | self |
| `test_verify_cyl_aniso_ring_cpu.py` | 2 | self-snapshot | Binding: `harness.verify` baselines of the azimuthal-spread and radial-confinement profiles (no closed form), plus qualitative ring-test asserts (heat follows field lines, cross-field leakage < tol, no new extrema) | Parrish & Stone 2005; Sharma & Hammett 2007 | `test_unit_aniso_conduction_cpu.py`, `test_unit_parabolic_conduction_cpu.py` |

## Operator-split parabolic block across MeshBlocks, AMR and MPI

Directory: `unit_tests/`. Each file is one decomposition of the same closed-form oracle; the
`_cpu` file of each family documents the oracle and the `_amr_cpu` / `_mpicpu` files point to it.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_verify_conduction_multiblock_cpu.py` | 1 | analytic | Global cosine diffusion eigenmode over 4 MeshBlocks: exp(λt) decay across block boundaries via `SyncParabolicGhosts`; energy conserved (#108) | closed form (diffusion eigenmode); Meyer, Balsara & Aslam 2014 | self |
| `test_verify_conduction_multiblock_mpicpu.py` | 1 | analytic | Same eigenmode over 4 MPI ranks | closed form (diffusion eigenmode) | self |
| `test_verify_fld_marshak_multiblock_cpu.py` | 1 | analytic | Grey FLD operator-split in the MHD timestep (#110): erfc Marshak wave, D=c/(3χ), over 4 MeshBlocks; radiation energy conserved | Marshak 1958, Zel'dovich & Raizer 1967 | self |
| `test_verify_fld_marshak_amr_cpu.py` | 1 | analytic | Same wave across a static-SMR coarse/fine boundary | Marshak 1958 | self |
| `test_verify_fld_marshak_multiblock_mpicpu.py` | 1 | analytic | Same wave over 4 MPI ranks | Marshak 1958 | self |
| `test_verify_mgfld_marshak_multiblock_cpu.py` | 1 | analytic | Multigroup FLD operator-split (#111): every group's erfc Marshak wave, D_g=c/(3χ_g), over 4 MeshBlocks; energy conserved | Marshak 1958, Zel'dovich & Raizer 1967 | self |
| `test_verify_mgfld_marshak_amr_cpu.py` | 1 | analytic | Same per-group waves across a static-SMR boundary | Marshak 1958 | self |
| `test_verify_mgfld_marshak_multiblock_mpicpu.py` | 1 | analytic | Same per-group waves over 4 MPI ranks | Marshak 1958 | self |
| `test_verify_mgfld_regrid_cpu.py` | 1 | analytic | Conservation: volume-weighted multigroup radiation energy invariant to round-off across a dynamic AMR refine/derefine (#111) | conservation identity | self |
| `test_verify_mgfld_regrid_mpicpu.py` | 1 | analytic | Same across a cross-rank load-balance regrid | conservation identity | self |
| `test_verify_grey_resb_regrid_cpu.py` | 1 | analytic | Conservation: grey `erad` and frozen `bphi` volume integrals invariant to round-off across dynamic AMR regrids | conservation identity | self |
| `test_verify_grey_resb_regrid_mpicpu.py` | 1 | analytic | Same across ranks | conservation identity | self |
| `test_verify_local_coeff_regrid_cpu.py` | 2 | self-consistency | Dynamic-AMR gate for the per-cell operator coefficient fields `eta_resb` (#207) and `fld_chi_cell` (#204) (#266): a real tabulated_3t gas with smooth ρ and T_e variation runs refine-then-derefine cycles (1 rank; 4 ranks with cross-rank migration). At every AMR check the stored fields equal η(ρ,T_e)/χ(ρ,T_e) recomputed from the current state (active cells, rel 1e-12); then both fields are overwritten with NaN, and B_φ, E_rad and u0 must stay finite to the end. So every reader rebuilds the field from u0 first, and an unpacked regrid cannot leak stale values (removing a pre-read refresh fails the test) | identity + NaN poison | `test_unit_resb_eta_local_cpu.py`, `test_unit_fld_local_opacity_refresh_cpu.py` |
| `test_verify_local_coeff_regrid_mpicpu.py` | 2 | self-consistency | Same gate across ranks (np 4) | fresh evaluation on the current state | self |
| `test_verify_aniso_conduction_multiblock_cpu.py` | 1 | analytic | Anisotropic conduction operator-split (#112): field-aligned cosine mode decays as exp(λ∥t); perpendicular mode frozen; ring keeps heat on field lines; energy conserved; embedded RED→GREEN without the exchange | closed form; Parrish & Stone 2005; Sharma & Hammett 2007 | self |
| `test_verify_aniso_conduction_amr_cpu.py` | 1 | analytic | Same oracle across a static-SMR boundary | closed form | self |
| `test_verify_aniso_conduction_multiblock_mpicpu.py` | 1 | analytic | Same oracle over 4 MPI ranks | closed form | self |
| `test_verify_resb_bphi_multiblock_cpu.py` | 1 | analytic | Cylindrical resistive B_φ operator-split (#113): Bessel-J₁ eigenmode on the full disk over 4 radial MeshBlocks; J₁-projected decay vs analytic; embedded RED→GREEN without the exchange | closed form (Bessel-J₁); Abramowitz & Stegun 1972; Meyer et al. 2014 | self |
| `test_verify_resb_bphi_amr_cpu.py` | 1 | analytic | Same eigenmode across a static-SMR radial boundary | closed form (Bessel-J₁) | self |
| `test_verify_resb_bphi_multiblock_mpicpu.py` | 1 | analytic | Same eigenmode on a radial annulus over 4 MPI ranks | closed form (Bessel-J₁) | self |
| `test_verify_composite_parabolic_cpu.py` | 1 | analytic | `CompositeParabolicOperator` (#114, ADR-0009): summed action (λ₁+λ₂)(E−E₀) to machine precision; dt = min over operators; super-step reproduces exp((λ₁+λ₂)t); embedded RED→GREEN for an overwriting composite | closed form; Meyer et al. 2014; ADR-0009 | self |
| `test_verify_composite_parabolic_mpicpu.py` | 1 | analytic | Same, plus the global min-dt all-reduce across ranks with per-rank density | closed form | self |
| `test_verify_strang_coupling_cpu.py` | 1 | analytic | Strang-split coupled timestep (#115, ADR-0009): uniform mode equals exactly two dt/2 backward-Euler coupling steps (host quartic oracle) to round-off; bump mode conserves E_r+E_gas to round-off; embedded RED→GREEN | closed form (backward-Euler quartic, #23); exact conservation | self |
| `test_verify_strang_coupling_mpicpu.py` | 1 | analytic | Bump-mode exact conservation over 2 MPI ranks (global min-dt reduce) | exact conservation | self |
| `test_verify_tabulated_mhd_energy_cpu.py` | 1 | analytic | Live tabulated-3T MHD update on the Al table (#162): total energy and electron-energy scalar conserved to round-off; cached T match the table forward relation; tabulated pressure drives flow. Static cylindrical leg (#282): uniform field-free tabulated gas in an r-cylinder (axis + wall) stays at rest, max\|v_r\| < 1e-10 c_s (geometric source carries the table p_gas) | conservation identities; table round trip; exact static equilibrium | self |

## Circuit drive (ADR-0005)

Directories: `unit_tests/`, `cylindrical/`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_unit_drive_source_cpu.py` | 1 | analytic | Prescribed I(t) waveforms and tabulated interpolation at known samples; B_φ=μ₀I/(2πr); z2173 trace checked against published characteristics (peak ~20 MA, rise ~100 ns) | closed form (Ampère's law); McBride et al. PRL 109, 135004 (2012), Fig. 1(d) | self |
| `test_unit_lumped_circuit_cpu.py` | 1 | analytic | Series-RLC analytic step response (under/overdamped, capacitor voltage, RL limit); mode-B/C V_load handling | closed form (RLC step response) | self |
| `test_unit_faraday_voltage_cpu.py` | 1 | analytic | Poloidal flux Φ=∬B_φ dr dz vs discrete sum; V_load=dΦ/dt vs analytic rate | closed form (Faraday's law) | self |
| `test_unit_maglif_si_calibration_cpu.py` | 1 | analytic | SI drive calibration (#174, ADR-0010): calibrated magnetic pressure = closed form μ₀I²/(8π²r²) at the z2173 peak; raw-MA drive grossly wrong; table unit scaling node-for-node | closed form (magnetic pressure) | self |
| `test_verify_driven_liner_cpu.py` | 1 | analytic | Thin-shell ODE m_l·d²R/dt²=−μ₀²I²/(4πR) with the same I(t), m_l, R₀; binding: trajectory within TRAJ_RTOL, monotone implosion. Baseline is a regression guard | closed form (thin-shell ODE) | self |
| `test_verify_coupled_liner_cpu.py` | 1 | analytic | Binding: flux conservation L·I+Φ=V_oc·t (residual < 2%); Faraday V_load=dΦ/dt; thin-shell trajectory from the measured I(t); stagnation voltage spike. Baseline is a regression guard | closed form (flux conservation); arXiv:2504.10760 | self |
| `test_verify_maglif_circuit_cpu.py` | 1 | analytic | Maglif-path drive modes B/C (#236): mode B I(t), V_C(t) vs a fine-step RK4 reference of the same RLC ODE; mode C flux conservation L·I+Φ=V_oc·t and Faraday tally | closed form + ODE reference; arXiv:2504.10760 §2.2.1/§3.5 | self |
| `test_verify_maglif_circuit_mpicpu.py` | 1 | analytic | Mode-C flux conservation on 2 MPI ranks (reduction MPI-safety) | closed form (flux conservation) | self |
| `test_verify_maglif_bz_flux_cpu.py` | 1 | analytic | B5/B6 axial premagnetization (#237): `bz0_tesla` SI init, ideal-MHD flux freezing B_z/ρ = B_z0/ρ_0 in the fuel at >10× compression, BR (Ellison Eq. 17) history column vs profile re-integration, converging flux conservation BR·R = B_z0·R_0² (contact-mixing loss 29/19/12% at 256/512/1024 zones, CR≈5: the f-weighted BR is biased low and needs paper-like resolution at B5 stagnation), wedge max\|div B\| at round-off | flux freezing + SI calibration + Eq. 17; arXiv:2504.10760 §3.5 | self |
| `test_verify_maglif_bz_flux_mpicpu.py` | 1 | analytic | BR / R_fuel history on 4 MPI ranks vs profile re-integration (global-reduction MPI safety, #237) | Eq. 17 re-integration | self |

## Geometry, integrators, and scaffolding

Directories: `unit_tests/`, `verification/`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_unit_coord_geometry_cpu.py` | 1 | analytic | Cartesian accessors return analytic uniform-grid constants; flux divergence reduces to (F_{i+1}−F_i)/dx bit-for-bit | closed form (Cartesian metric) | self |
| `test_unit_rkl2_sts_cpu.py` | 1 | analytic | RKL2 amplification factor R_s(z)=1+z+z²/2+O(z³); 2nd-order convergence vs exp(λt); stage count; L2 stability at 256× dt_exp | Meyer, Balsara & Aslam 2014 | self |
| `test_verify_stiffness_diagnostic_cpu.py` | 1 | analytic | Per-operator FE dt_exp, CFL dt, RKL2 stage count and STS routing reproduced exactly on a controlled config (#109) | closed form; Meyer et al. 2014; NRL Plasma Formulary | self |
| `test_unit_fld_amr_flux_correction_cpu.py` | 1 | analytic | Operator-split diffusion conserves across an AMR fine/coarse boundary (residual at round-off) | closed form (conservation identity) | self |
| `test_unit_gauss_legendre_cpu.py` | 1 | analytic | Spin-weighted spherical-harmonic cross-integrals are δ functions on the Gauss–Legendre grid | closed form (orthonormality) | self |
| `test_unit_ohmic_electron_heating_cpu.py` | 1 | analytic | Ohmic η\|J\|² on electrons consistent with the EMF; 2T coupling to radiation; ions untouched; total energy conserved | closed form (energy identities) | self |
| `test_unit_maglif_temperature_seed_cpu.py` | 1 | analytic | Counter-based Gaussian temperature seed: sample moments converge to Normal(0,δT); envelope/floor/reproducibility exact | closed form; Ellison et al. 2025 Eq. 16 | self |
| `test_unit_sample_cpu.py` | n/a | infrastructure | Demonstration scaffold for the auto-collection contract; `ApproxEqual` vs hard-coded values — not a physics oracle | — | — |
| `test_unit_verify_baseline_missing_cpu.py` | n/a | infrastructure | `harness.verify` fails fast on a missing baseline, writes nothing, captures only under `ATHENAK_UPDATE_BASELINES=1` (#226) — harness contract, not a physics oracle | — | — |

## MagLIF integrated benchmarks — code-unit surrogates

Directory: `cylindrical/`. The ladder follows the FLASH MagLIF benchmarks of **Ellison et al. 2025
(arXiv:2504.10760)** (ADR-0005). Every row here runs a nondimensional code-unit MagLIF setup, and
**no experimental comparison in this section is binding**. For the four benchmark surrogates
(`mrt`, `mmrt`, `rm`, `icf`) the binding assertions are a committed `harness.verify` baseline plus
qualitative gates (Layer 2), and their experiment comparisons go to the scorecard with
`binding=False`. The other rows (IC test, AMR test, smoke guards) state their own oracle.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_maglif_cpu.py` | 1 | analytic | Initial conditions only. Binding: layered densities, uniform B_z=bz0, B_r=0, drive field B_φ=μ₀I/(2πr) within 2%, single-mode mirror symmetry / roughness asymmetry. The driven run is a smoke check (finite, inward velocity); no evolution oracle, no baseline | closed form (IC formulas) | self |
| `test_verify_maglif_mrt_cpu.py` | 2 | self-snapshot | B1 single-mode MRT surrogate, full coupled stack. Binding: baseline + qualitative gates (finite, convergence, front inward, seed amplitude, seeded-mode dominance, radiograph modulation grows, coupled energy budget). **No growth bar is asserted**: the former `GROWTH_MIN` was deleted. Reported: Sinars-2011 curve as growth factor G(t)=a/a₀ | Ellison et al. 2025; Sinars PoP 18, 056301 (2011) | `test_verify_driven_liner_cpu.py`, `test_verify_strang_coupling_cpu.py`; TODO(#120) |
| `test_verify_maglif_mmrt_cpu.py` | 2 | self-snapshot | B2 multi-mode MRT surrogate, coupled stack. Binding: baseline + qualitative gates (finite, convergence, seed RMS, driven-vs-fuel asymmetry, multi-mode participation, growth/radiograph signs). **No growth bar is asserted** (former `GROWTH_MIN` deleted). Reported: McBride-2012 curve (still `pending_digitization`, #122) | Ellison et al. 2025; McBride PRL 109, 135004 (2012) | `test_verify_driven_liner_cpu.py`, `test_verify_strang_coupling_cpu.py`; TODO(#122/#155) |
| `test_verify_maglif_rm_cpu.py` | 2 | self-snapshot | B3 converging single-mode RM surrogate, coupled stack. Binding: baseline + qualitative gates incl. a_outer > `GROWTH_MIN`=1.3·a₀ (a code-chosen floor, not an experimental value), dominance, coupled energy budget. Nothing compared with Knapp 2020 | Ellison et al. 2025 | `test_verify_driven_liner_cpu.py`, `test_verify_strang_coupling_cpu.py`; TODO(#119): the experiment assert is `test_verify_maglif_rm_si_gpu.py` |
| `test_verify_maglif_icf_cpu.py` | 2 | self-snapshot | B4 ICF surrogate, coupled stack. Binding: baseline + qualitative gates (finite, convergence-and-rebound, mass sanity). Reported: Knapp-2017 min radius, peak density, confinement time, inner-radius trajectory | Ellison et al. 2025; Knapp PoP 24, 042708 (2017) | `test_verify_driven_liner_cpu.py`, `test_verify_strang_coupling_cpu.py`; TODO(#121) |
| `test_verify_maglif_amr_cpu.py` | 1 | analytic | MagLIF on AMR. Binding analytic oracle: div(B)=0 identity (boundary-independent). Also binding, self-consistency: the AMR run matches the uniform-grid AthenaK run (`RADIUS_RTOL`, `MAXDENS_RTOL`), resting on the uniform-grid anchors `test_verify_cyl_lwave_cpu.py` / `test_verify_driven_liner_cpu.py`. Baseline is a regression guard | Balsara 2001; Toth & Roe 2002; ADR-0004 | self |
| `test_verify_maglif_rz_smr_cpu.py` | 1 | analytic | MagLIF-like seeded liner on a statically refined native (r,z) mesh, plus an adaptive run that refines and derefines (#247). Binding analytic oracle: max\|div(B)\| < 1e-10 every row in the SMR, uniform and adaptive runs. Also binding, self-consistency: the SMR implosion matches the uniform fine (r,z) grid (`RADIUS_RTOL` 2e-3, measured 1.3e-4; `MAXDENS_RTOL` 0.02, measured 4e-3) | Balsara 2001; Toth & Roe 2002; ADR-0016 | `test_unit_rz_prolong_divb_cpu.py`, `test_verify_maglif_rz_wedge_cpu.py` |
| `test_verify_maglif_smoke_cpu.py` | 2 | self-consistency | Per-PR integration-rot guard (#117): low-res multi-block single-mode MRT on the full coupled stack. NOT baseline-pinned; binding: finite state, sane `erad` energy budget (the coupled-stack-on discriminator), liner converges, seeded mode grows (`GROWTH_MIN`=1.0) | qualitative MRT signature | `test_verify_strang_coupling_cpu.py`, `test_verify_driven_liner_cpu.py`; TODO(#120) |
| `test_verify_maglif_smoke_gpu.py` | 2 | self-consistency | GPU twin of the smoke guard (#139); same qualitative gates (`GROWTH_MIN`=1.0); GPU-only | qualitative MRT signature | `test_verify_strang_coupling_cpu.py`, `test_verify_driven_liner_cpu.py`; TODO(#120) |
| `test_verify_maglif_bigblock_gpu.py` | 2 | self-consistency | #297: MeshBlocks with 512 and 1024 radial zones run on the GPU (team scratch above the 48 KiB shared-memory limit falls back to level 1, or the team size is capped) and give the same final fields (ρ, v, e, B, fuel tracer) and history (mass, etot, R_fuel, BR) as the same mesh in 256-zone MeshBlocks, to 1e-12 relative; also a 3-D (r, φ, z) wedge with a single-mode perturbation, 1×512 vs 2×256 | the result must not depend on the MeshBlock split | `test_verify_maglif_bz_flux_cpu.py` |

## MagLIF faithful-benchmark family — dimensional Ellison replications

Directories: `cylindrical/`, `unit_tests/`. Faithful setups (real z2173 drive, SI geometry,
tabulated IONMIX EOS where wired). `_gpu` files run only under `run_test_suite.py --gpu`.
Unless a row says otherwise, the experimental comparison is **reported** (`binding=False`).

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_verify_maglif_b1_sinars_gpu.py` | 2 | self-snapshot | Faithful B1 (#120), paper resolution, GPU. Binding: baseline + qualitative single-mode gates incl. a_outer growth > `GROWTH_MIN`=1.5× (still asserted here), dominance, radiograph modulation grows, pert_amp=0 control stays 1-D. Reported: Sinars-2011 spike-bubble curve and the ρ=0.1 g/cc contour observable. Baseline (R_liner, R_front, a_outer, rad_mod, a_sb, a_sb_raw, a_contour) recaptured on an A100 from main 46c6a053 (post-#211/#220/#231) for t ≤ 115 ns, the run-in before the inner face reaches the axis (#214); mass gain through ox1 tracked in #291, gate re-anchoring in #292 | Sinars PoP 18, 056301 (2011); Ellison et al. 2025 | `test_unit_maglif_si_calibration_cpu.py`, `test_verify_driven_liner_cpu.py`; TODO(#120): flip the Sinars verdict to binding |
| `test_verify_maglif_b1_tabulated_cpu.py` | 2 | self-consistency | Faithful B1 at reduced resolution on CPU (#174). Binding: e_ele > 0 in the liner at t=0, implosion, pert_amp=0 control stays 1-D (std < 1e-6), loose two-grid convergence ratio (< 0.15). No baseline, no experiment comparison | — | `test_unit_maglif_si_calibration_cpu.py`, `test_unit_tabulated_mhd_c2p_cpu.py`; TODO(#120) |
| `test_verify_maglif_b1_rz_wedge_cpu.py` | 2 | self-consistency | Faithful B1 (reduced 72×16, to 90 ns) on the native (r,z) mesh vs the same deck on the nx2=4 φ-wedge (#246, ADR-0016); axisymmetric IC. Binding: identical step sequence, wedge φ-independent, every primitive field (ρ, v, B, e_ele) equal to round-off (`FIELD_RTOL`) at every snapshot. Heavy tier | — | `test_verify_cyl_rz_cpu.py` |
| `test_verify_maglif_b1_operators_gpu.py` | 2 | self-consistency | Per-operator attribution (#175, ADR-0012). Binding: each operator changes amplitude(t) vs the operator-off run at the same grid, stays finite, its pert_amp=0 control stays 1-D. Reported: per-operator scorecard rows | — | `test_verify_resb_bphi_multiblock_cpu.py`, `test_verify_fld_marshak_multiblock_cpu.py`, `test_verify_aniso_conduction_multiblock_cpu.py`, `test_unit_matter_radiation_coupling_cpu.py`; TODO(#120) |
| `test_verify_maglif_b1_coupled_gpu.py` | 1 | analytic | Radiation-OFF coupled-stack stability gate (#192/#195). Binding analytic oracle: max\|div B\| < DIVB_MAX on the 288/432/576 legs. Also binding, self-consistency (no external reference): density bound, growth floor `GROWTH_MIN_NORAD`=1.2, and grid convergence of the 432/576 pair, which rests on the `CONV_*_RTOL` bands that are not yet grounded (TODO in `test_unit_maglif_grid_convergence_cpu.py`). Sinars curve not evaluated | closed form (solenoidal identity) | self |
| `test_verify_maglif_b1_coupled_radon_gpu.py` | 1 | analytic | Radiation-ON stability gate (#194). Binding: max\|div B\| < DIVB_MAX, erad ≥ 0, finite energy, density bound, on paper and refined legs to 70 ns. No convergence verdict (#199), no experiment comparison | closed form (solenoidal identity, positivity) | self |
| `test_verify_maglif_b2_ellison_cpu.py` | 2 | self-snapshot | Faithful B2 Stage 1 (#163). Binding: Ellison qualitative morphology (structure develops and grows, finite dominant mode at sub-mm λ, multi-mode) vs the δT=0 control that must stay 1-D, plus baseline. Reported: McBride `growth_fraction` (#155) | Ellison et al. 2025 §3.2; McBride 2012/2013 | `test_unit_maglif_si_calibration_cpu.py`, `test_verify_driven_liner_cpu.py`; TODO(#155) |
| `test_verify_maglif_b4_icf_si_cpu.py` | 2 | self-snapshot | Faithful B4 (#121) at reduced resolution. Binding: baseline + qualitative gates. Reported: Knapp-2017 min radius, peak density, confinement time, inner-radius trajectory; density profile `PENDING` | Knapp PoP 24, 042708 (2017) | `test_verify_driven_liner_cpu.py`, `test_verify_cyl_zpinch_cpu.py`; TODO(#121) |
| `test_verify_maglif_mmrt_gpu.py` | 2 | self-snapshot | B2 multi-mode MRT at paper resolution, GPU (#122). Binding: baseline + qualitative gates (seed RMS, convergence, driven-surface growth, driven > fuel growth, multi-mode, radiograph modulation grows). No experimental datum is compared: the scorecard gets a `QUALITATIVE-MATCH` row with `experiment=None` (`binding=False`) | Ellison et al. 2025; McBride 2012 | `test_verify_driven_liner_cpu.py`, `test_verify_cyl_lwave_cpu.py`; TODO(#155) |
| `test_unit_b1_amp_metrics_cpu.py` | 1 | analytic | B1 amplitude reductions (spike-bubble, limb edge, band limit) on synthetic traces of known amplitude; no simulation | closed form (synthetic traces) | self |
| `test_unit_b1_contour_observable_cpu.py` | 1 | analytic | Paper ρ-contour observable (#222) on synthetic density fields of known excursion, incl. threshold insensitivity; no simulation | closed form; Ellison et al. 2025 Fig. 3 | self |
| `test_unit_b1_deck_geometry_cpu.py` | 1 | literature | Committed B1 deck matches the stated Series-1 target: r_in 2.876 mm, r_out 3.168 mm, λ 400 µm, δ 20 µm (#219) | Ellison et al. 2025 §3.1; Sinars 2011 | self |
| `test_unit_maglif_grid_convergence_cpu.py` | 2 | self-snapshot | Grid-convergence band logic on AthenaK's own recorded #195 bracket numbers (hard-coded): refined/2x converged, paper/refined rejected on ρ_max. Pins the band arithmetic, not an independent truth | — | none (gap); TODO: ground the 5% ρ_max band in a Richardson estimate from a third grid leg |

## Experimental ground-truth oracle and quantitative-anchor family (ADR-0008)

Directories: `verification/`, `cylindrical/`. The **Layer-1 experimental oracle** for the
Ellison benchmark replications: digitized/stated data from the primary Sandia papers, never
another code. The data live in `verification/ground_truth/` (one JSON file per benchmark, each
datum with source paper + figure + DOI + extraction method; status table in
`verification/ground_truth/README.md`). `verification/ground_truth_oracle.py` loads it,
validates provenance, and compares within max(experimental error, digitization error). The
`verification/` rows are component tests (no simulation) that check the committed datums and the
compare/scorecard/overlay dispatch.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_verify_ground_truth_oracle_cpu.py` | 1 | literature | Committed experimental data for Ellison 1–4; provenance-validated load + tolerance-band compare (component test) | Sinars 2011 [10.1063/1.3560911]; McBride 2012 [10.1103/PhysRevLett.109.135004] / 2013 [10.1063/1.4803079]; Knapp 2020 [10.1063/5.0013194]; Knapp 2017 [10.1063/1.4981206] | self |
| `test_verify_scorecard_cpu.py` | n/a | infrastructure | Scorecard gating on synthetic datums: in-band → PASS, out-of-band → FAIL, pending → PENDING (never a silent pass), binding vs reported marking; overlay renders. One test also checks the committed B4 `confinement_time` is 14 ns and not pending | — | — |
| `test_verify_scorecard_ratchet_cpu.py` | n/a | infrastructure | Scorecard ratchet (#228) on synthetic rows: PASS→FAIL, FAIL→PENDING, a row or every row disappearing, and binding→reported are regressions; improvements and new rows must update `scorecard_ratchet.json`; the update switch prints what it accepts, refuses an empty session and drops stale notes; the session hooks fail the session. Also checks the committed ratchet covers B1–B4 and tracks the B2 growth fraction as PENDING (#229) | — | — |
| `test_verify_xdist_parallel_cpu.py` | n/a | infrastructure | pytest-xdist support (#275): two probe tests running at the same time under `pytest -n 2` keep their own cwd and `pgen_run_dir("maglif")` outputs (red on shared dirs), and the #228 ratchet gives the same exit status and violation lines under `-n 2` as serially (red when worker rows were not merged) | — | — |
| `test_verify_b1_curve_anchor_cpu.py` | 1 | literature | B1 Sinars curve datum is populated (11 points, promoted from pending in #154) with full provenance; populated compare branch records a non-binding row (component test) | Sinars PoP 18, 056301 (2011) | self |
| `test_verify_b2_curve_anchor_cpu.py` | n/a | infrastructure | Pending/populated dispatch: the committed B2 McBride curve datum has no value yet (`pending_digitization`) and records PENDING; the populated branch runs on synthetic points | — | — |
| `test_verify_b2_growth_fraction_cpu.py` | 1 | literature | B2 `growth_fraction` datum (0.10, band 0.05) discriminates in/out of band; `mcbride_b2_anchor` reductions; fit laws; reported-not-binding contract (component test). #263: McBride bulk spike/bubble reduction (dominant-bubble edge + spike centre of mass) on synthetic liners -- single mode vs a dense-quadrature centre-of-mass oracle, flat surface gives nan (not 1/2) at t=0, off-tip needle extremes ignored, fixed-amplitude grid noise does not inflate it under refinement while max/min does (analytic noiseless oracle), bubble edge continuous across near-tied modes and equal to the real bubbles' depth with a secondary in-band mode or a box-scale k=1 hump (dense-search local-minimum oracle; numpy only, CI has no scipy), Nyquist zigzag neither the dominant mode nor in the edge | McBride 2012/2013; closed-form cylinder integrals (quadrature) | self |
| `test_verify_b3b4_trajectory_anchor_cpu.py` | 1 | literature | B3 liner/shock and B4 inner-radius v3 trajectory datums (30/30/6 points) and B4 `confinement_time` (14 ns, promoted from pending in #156) compare without `PendingDatumError` (component test) | Knapp 2020; Knapp 2017 | self |
| `test_verify_maglif_rm_si_gpu.py` | 1 | literature | **QUANTITATIVE ANCHOR (#119), GPU only.** SI converging RM (Knapp "Decel" target). **Binding:** `rm_growth_factor` (4.8 ± 1.92) vs the committed datum. **Printed only (not asserted, not in the scorecard):** `rm_shock_interface_velocity_ratio` (1.369 ± 0.16) — an ideal γ-law EOS cannot reproduce the Be Hugoniot. The sign check v_s ≥ 0.9·v_i is asserted only when ≥ 3 shock samples are tracked (otherwise it is skipped with a print). Plus v_i > 0, dominance, baseline | Knapp PoP 27, 092707 (2020) [10.1063/5.0013194] | self |
| `test_verify_maglif_rm_anchor_cpu.py` | 2 | self-snapshot | Compact CPU B3 anchor (#144). Binding: baseline + qualitative convergence signature (finite, rod converges and rebounds, seeded mode dominant). Reported: `rm_growth_factor`, velocity ratio, liner/shock trajectories | Knapp PoP 27, 092707 (2020) | `test_verify_maglif_rm_si_gpu.py` (Layer 1, GPU), `test_verify_driven_liner_cpu.py`; TODO(#119) |

## B6 baseline reference — Ruiz 2023 current-scaling transcription (#241, ADR-0008)

Directory: `unit_tests/`. The B6 replication (MagLIF current-scaling study, Ellison Sec. 3.6)
defers every baseline number to Ruiz 2023 Paper II; the Ellison preprint's "Table 3" pointer is a
**dangling reference** (no such table exists in the preprint), so the source of record is the Ruiz
Sec. III text (20-MA anchor load + Fig. 1 circuit element values) plus a committed digitization of
the Fig. 2 open-circuit voltage trace (`digitization_review/`, flagged for human QC). The committed
reference is `verification/reference/b6_ruiz2023_current_scaling.json`; the loader /
similarity-scaling generator is `verification/b6_ruiz_scaling.py`.

| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |
|------|-------|-------------|---------------------|----------|---------------|
| `test_unit_b6_ruiz_scaling_cpu.py` | 1 | literature | Stated 20-MA anchor load + circuit elements; generated 40/60-MA parameters recover the committed power-law exponents (Ruiz Eqs. (26)–(29), (17), (22)–(25)); generated 60-MA load matches the paper's stated values within ≤6%; digitized Fig. 2 trace reproduces φ₀ ≈ 8 MV, t_φ ≈ 100 ns and scales as (I_max/I₀)^1.529 | Ruiz PoP 30, 032708 (2023) [10.1063/5.0126699]; Ellison et al. 2025 Eqs. (18)–(23) | self |

---

## Layer-2 rows and reported-only comparisons

**Layer 2, `self-snapshot`** (a committed baseline is binding): `test_verify_cyl_field_loop_cpu.py`,
`test_verify_cyl_aniso_ring_cpu.py`, `test_verify_maglif_mrt_cpu.py`, `test_verify_maglif_mmrt_cpu.py`,
`test_verify_maglif_rm_cpu.py`, `test_verify_maglif_icf_cpu.py`, `test_verify_maglif_b1_sinars_gpu.py`,
`test_verify_maglif_b2_ellison_cpu.py`, `test_verify_maglif_b4_icf_si_cpu.py`,
`test_verify_maglif_mmrt_gpu.py`, `test_verify_maglif_rm_anchor_cpu.py`,
`test_unit_maglif_grid_convergence_cpu.py` (numbers hard-coded from earlier AthenaK runs, no
baseline file).

**Layer 2, `self-consistency`** (AthenaK vs AthenaK, no baseline): `test_verify_maglif_smoke_cpu.py`,
`test_verify_maglif_smoke_gpu.py`, `test_verify_maglif_b1_tabulated_cpu.py`,
`test_verify_maglif_b1_operators_gpu.py`, `test_unit_fld_grey_local_chi_cpu.py`,
`test_unit_fld_local_opacity_refresh_cpu.py`, `test_unit_fld_opacity_local_wiring_cpu.py`,
`test_verify_maglif_b1_rz_wedge_cpu.py`, `test_verify_maglif_rz_wedge_cpu.py`.

**Open verification gap.** The grid-convergence bands (`CONV_*_RTOL` in
`cylindrical/maglif_grid_convergence.py`) are not grounded: `test_unit_maglif_grid_convergence_cpu.py`
has no Layer-1 method anchor (its TODO is in the row), and the binding grid-convergence assert in
`test_verify_maglif_b1_coupled_gpu.py` rests on the same bands. Every Layer-2 row other than
`test_unit_maglif_grid_convergence_cpu.py` names at least one Layer-1 anchor. Two Layer-1 rows also
carry binding self-convergence asserts with no external reference
(`test_verify_multigroup_lf_convergence_cpu.py`) or an AMR-vs-uniform match
(`test_verify_maglif_amr_cpu.py`); their rows say so.

**Experimental comparisons that are reported, not asserted.** In the scorecard with
`binding=False`: B1 Sinars curve (`test_verify_maglif_mrt_cpu.py`,
`test_verify_maglif_b1_sinars_gpu.py`); B2 McBride curve, still pending (`test_verify_maglif_mmrt_cpu.py`)
and `growth_fraction` (`test_verify_maglif_b2_ellison_cpu.py`); B3 growth factor, velocity ratio and
trajectories (`test_verify_maglif_rm_anchor_cpu.py`); B4 scalars and trajectory
(`test_verify_maglif_icf_cpu.py`, `test_verify_maglif_b4_icf_si_cpu.py`). Printed only, not in the
scorecard: the B3 velocity ratio in `test_verify_maglif_rm_si_gpu.py`. `test_verify_maglif_mmrt_gpu.py`
compares no experimental datum (its scorecard row is `QUALITATIVE-MATCH` with `experiment=None`).
The only binding simulation-vs-experiment assert in the suite is the B3 `rm_growth_factor` in
`test_verify_maglif_rm_si_gpu.py` (GPU only, not in CPU CI).

**Corrections made in #227.** The previous index (last edited 2026-05-30) said the B1/B2/B3 coupled
benchmarks had `GROWTH_MIN` "re-anchored 1.5→1.3". In the code, the B1 and B2 `_cpu` surrogates
**deleted** `GROWTH_MIN` and only report the experiment curve; only the B3 `_cpu` surrogate asserts
`GROWTH_MIN = 1.3`; the faithful B1 GPU run still asserts `GROWTH_MIN = 1.5`. The previous index also
said the B3 GPU test "validates" the shock/interface velocity ratio; the code prints it and does not
assert it.

### History of the adoption-time gaps

The four snapshot-only tests flagged when ADR-0008 was adopted were grounded by V-series slices:
planar `sod` (V4 / #79, now Layer 1), `cyl_aniso_ring` (V6 / #81, Layer 2 with anchors), `cyl_blast`
(V7 / #82, now Layer 1), and `cyl_field_loop` (V8 / #83, Layer 2 with the div(B) anchor).
