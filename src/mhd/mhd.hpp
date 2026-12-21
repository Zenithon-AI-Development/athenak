#ifndef MHD_MHD_HPP_
#define MHD_MHD_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mhd.hpp
//  \brief definitions for MHD class

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "bvals/bvals.hpp"
#include "eos/eos_table_3t.hpp"  // tabulated 3T (IONMIX) EOS state on the package (#159)
#include "eos/ei_equilibration.hpp"  // electron-ion temperature equilibration (#234)
#include "opacity/multigroup_opacity.hpp"  // per-cell grey chi(rho,Te) lookup (#204)
#include "diffusion/local_resistivity.hpp"  // per-cell resb eta(rho,Te) params (#207)

// forward declarations
namespace parabolic {
class CompositeParabolicOperator;
class ImplicitDiffusionSolver;
class ParabolicIntegrator;
class ParabolicOperator;
}
class EquationOfState;
class Coordinates;
class Viscosity;
class Resistivity;
class Conduction;
class SourceTerms;
class OrbitalAdvectionCC;
class OrbitalAdvectionFC;
class ShearingBoxCC;
class ShearingBoxFC;
class Driver;
class FLDGreyOperator;
class FLDMultigroupOperator;
class AnisotropicConductionOperator;
class ResistiveBphiOperator;
namespace hed {
class HEDSources;
}

// function ptr for user-defined MHD boundary functions enrolled in problem generator
namespace mhd {
using MHDBoundaryFnPtr = void (*)(int m, Mesh* pm, MHD* pmhd, DvceArray5D<Real> &u);
}

// constants that enumerate MHD Riemann Solver options
enum class MHD_RSolver {advect, llf, hlle, hlld, roe,   // non-relativistic
                        llf_sr, hlle_sr,                // SR
                        llf_gr, hlle_gr};                       // GR

//----------------------------------------------------------------------------------------
//! \struct MHDTaskIDs
//  \brief container to hold TaskIDs of all mhd tasks

struct MHDTaskIDs {
  TaskID savest;
  TaskID opsfld;
  TaskID opsmgfld;
  TaskID opsacond;
  TaskID opsresb;
  TaskID cplb;       // matter-radiation coupling, before (Strang) -- outside super-step
  TaskID strangb;    // half parabolic super-step, before (Strang)
  TaskID stranga;    // half parabolic super-step, after  (Strang)
  TaskID cpla;       // matter-radiation coupling, after  (Strang) -- outside super-step
  TaskID eiqb;       // e-i equilibration, before (Strang) -- half step (#234)
  TaskID eiqa;       // e-i equilibration, after  (Strang) -- half step (#234)
  TaskID opseiq;     // e-i equilibration, full step (Lie path, #234)
  TaskID cplmgb;     // multigroup matter-radiation coupling, before (Strang, #230)
  TaskID cplmga;     // multigroup matter-radiation coupling, after  (Strang, #230)
  TaskID hedsrc;     // HED energy sources (#235): once per step, or the first half (#397)
  TaskID hedsa;      // #397: after-side HED source half (strang_order = 2)
  TaskID prefb;      // #287: ghost exchange + ConsToPrim after the before-side split
  TaskID prefa;      // #287: the same after the after-side split tasks
  TaskID irecv;
  TaskID copyu;
  TaskID flux;
  TaskID sendf;
  TaskID recvf;
  TaskID rkupdt;
  TaskID srctrms;
  TaskID sendu_oa;
  TaskID recvu_oa;
  TaskID restu;
  TaskID sendu;
  TaskID recvu;
  TaskID sendu_shr;
  TaskID recvu_shr;
  TaskID efld;
  TaskID efldsrc;
  TaskID sende;
  TaskID recve;
  TaskID ct;
  TaskID sendb_oa;
  TaskID recvb_oa;
  TaskID restb;
  TaskID sendb;
  TaskID recvb;
  TaskID sendb_shr;
  TaskID recvb_shr;
  TaskID bcs;
  TaskID prol;
  TaskID c2p;
  TaskID newdt;
  TaskID csend;
  TaskID crecv;
};

namespace mhd {

//----------------------------------------------------------------------------------------
//! \class MHD

class MHD {
 public:
  MHD(MeshBlockPack *ppack, ParameterInput *pin);
  ~MHD();

  // data
  ReconstructionMethod recon_method;
  MHD_RSolver rsolver_method;
  EquationOfState *peos;   // chosen EOS

  // Tabulated 3T (IONMIX) real-material EOS state, populated ONLY when eos=tabulated_3t
  // (issue [P1]/#159, ADR-0002/0007).  `eos_tbl` is the real-material EOS table read from
  // the .cn4 file (held on the MHD package); `derived_te`/`derived_ti` are the derived,
  // cached electron/ion temperature fields (ADR-0002 "temperatures are derived, cached
  // fields") the tabulated cons->prim closure fills.  Empty (and never touched) for the
  // ideal/isothermal EOS paths, so those stay byte-identical.
  eos_table_3t::EosTable3T eos_tbl;  // tabulated 3T EOS table (e->T inversion + lookups)
  DvceArray5D<Real> derived_te;      // derived cached electron temperature T_e(rho,e_ele)
  DvceArray5D<Real> derived_ti;      // derived cached ion temperature T_i(rho,e_ion)

  int nmhd;                // number of mhd variables (5/4 for ideal/isothermal EOS)
  int nscalars;            // number of passive scalars
  DvceArray5D<Real> u0;    // conserved variables
  DvceArray5D<Real> w0;    // primitive variables
  DvceFaceFld4D<Real> b0;  // face-centered magnetic fields
  DvceArray5D<Real> bcc0;  // cell-centered magnetic fields

  DvceArray5D<Real> coarse_u0;    // conserved variables on 2x coarser grid (for SMR/AMR)
  DvceArray5D<Real> coarse_w0;    // primitive variables on 2x coarser grid (for SMR/AMR)
  DvceFaceFld4D<Real> coarse_b0;  // face-centered B-field on 2x coarser grid

  // Objects containing boundary communication buffers and routines for u and b
  MeshBoundaryValuesCC *pbval_u;
  MeshBoundaryValuesFC *pbval_b;
  MHDBoundaryFnPtr MHDBoundaryFunc[6];

  // Orbital advection and shearing box BCs
  OrbitalAdvectionCC *porb_u = nullptr;
  OrbitalAdvectionFC *porb_b = nullptr;
  ShearingBoxCC *psbox_u = nullptr;
  ShearingBoxFC *psbox_b = nullptr;

  // Object(s) for extra physics (viscosity, resistivity, thermal conduction, srcterms)
  Viscosity *pvisc = nullptr;
  Resistivity *presist = nullptr;
  Conduction *pcond = nullptr;
  SourceTerms *psrc = nullptr;

  // Grey flux-limited radiation diffusion (FLD), advanced operator-split (RKL2 STS) in
  // the MHD once-per-step slot (#110/[A3], ADR-0001).  `erad` is the standalone radiation
  // energy density E_r the operator diffuses; `pfld_op` is non-null only when grey FLD is
  // on AND operator-split is enabled, so default runs allocate nothing and stay
  // byte-identical (mirrors hydro's operator-split conduction).  Like erad_mg, `erad`
  // IS registered with the AMR regrid machinery (mesh_refinement.cpp /
  // load_balance.cpp, #248), so it survives a dynamic re-refinement.
  bool fld_operator_split = false;
  DvceArray5D<Real> erad;
  FLDGreyOperator *pfld_op = nullptr;
  // #330: opt-in backward-Euler grey FLD (`<mhd> fld_implicit`, default false): when set,
  // erad is advanced by parabolic::ImplicitSplitStep (Krylov + multigrid, Picard) in
  // place of the RKL2 super-step, in the Lie and the Strang slots alike
  parabolic::ImplicitDiffusionSolver *pfld_imp = nullptr;
  void AdvanceFLD(Driver *pdrive, Real dt);   // RKL2 or implicit, one call site
  int fld_implicit_report = 0;   // > 0: rank 0 prints solver counters every N steps
  int64_t fld_implicit_steps = 0;   // AdvanceFLD calls (2 per cycle with Strang)
  // pmesh->time (t^n of the cycle) of the call with the largest unconverged Picard change
  Real fld_implicit_tmax_unconv = -1.0;

  // #204: per-cell grey extinction chi(rho,Te) in place of the frozen SI-calibrated
  // constant.  `<mhd> fld_opacity_local=true` (requires eos=tabulated_3t) reads the
  // multigroup opacity table (default: the SAME cn4 file as the EOS, density axis
  // rescaled to g/cc via eos_mass_per_ion), allocates the erad-shaped `fld_chi_cell`,
  // and registers it with the grey operator (EnableLocalChi).  RefreshFldLocalChi()
  // re-fills the field from the live u0 (rho + electron energy -> Te closure -> grey
  // Rosseland mean); it is called once per super-step at the operator-split call sites
  // (the state, hence chi, is frozen across the RKL2 substages).  Default off ->
  // byte-identical scalar-chi behavior.
  bool fld_opacity_local = false;
  DvceArray5D<Real> fld_chi_cell;
  DvceArray5D<Real> fld_chi_coarse;                // coarse scratch (SMR/AMR exchange)
  MeshBoundaryValuesCC *pbval_fld_chi = nullptr;   // chi ghost exchange (#279)
  opacity::MultigroupOpacity fld_opac_tbl;
  Real fld_opac_dens_cgs = 1.0;   // code density -> opacity-table density [g/cc]
  Real fld_opac_len_cgs = 1.0;    // cm per code length (chi cgs -> 1/code-length)
  Real fld_chi_floor = 0.0;       // positive floor for the refreshed chi
  void RefreshFldLocalChi();

  // Multigroup flux-limited radiation diffusion (FLD), advanced operator-split (RKL2 STS)
  // in the same MHD once-per-step slot (#111/[A4], ADR-0001/ADR-0007).  `erad_mg` is the
  // standalone per-group radiation-energy field (var extent == number of photon-energy
  // groups) the multigroup operator diffuses; `pmg_op` is non-null only when multigroup
  // FLD is enabled, so default runs allocate nothing and stay byte-identical.  The
  // per-group arrays ARE registered with the AMR regrid machinery (mesh_refinement.cpp /
  // load_balance.cpp), so they survive a re-refinement; the operator owns the coarse
  // scratch used both per-substage (SyncParabolicGhosts) and by the regrid (RefineCC).
  bool mgfld_operator_split = false;
  DvceArray5D<Real> erad_mg;
  FLDMultigroupOperator *pmg_op = nullptr;

  // #217: per-cell per-group chi_g(rho,Te) for multigroup FLD (the multigroup analog of
  // #204).  `<mhd> mgfld_opacity_local=true` (requires eos=tabulated_3t) keeps the
  // multigroup table, allocates the erad_mg-shaped `mgfld_chi_cell` and registers it
  // with the operator (EnableLocalChi -> harmonic face mean); RefreshMgfldLocalChi()
  // re-fills it from the live u0 once per super-step.  Default off -> byte-identical.
  bool mgfld_opacity_local = false;
  DvceArray5D<Real> mgfld_chi_cell;
  DvceArray5D<Real> mgfld_chi_coarse;               // coarse scratch (SMR/AMR exchange)
  MeshBoundaryValuesCC *pbval_mgfld_chi = nullptr;  // chi_g ghost exchange (ngroups)
  opacity::MultigroupOpacity mgfld_opac_tbl;
  Real mgfld_opac_dens_cgs = 1.0;   // code density -> table density [g/cc]
  Real mgfld_opac_len_cgs = 1.0;    // cm per code length (chi cgs -> 1/code-length)
  Real mgfld_chi_floor = 0.0;       // positive floor for the refreshed chi_g
  void RefreshMgfldLocalChi();

  // Anisotropic (magnetized) Braginskii electron+ion thermal conduction, advanced
  // operator-split (RKL2 STS) in the MHD step (#112/[A5], ADR-0006/ADR-0001).
  // Unlike the FLD operators it diffuses the LIVE conserved energy (u0 IEN) field-aligned
  // along the frozen cell-centred B (bcc0), so no standalone array; `pacond_op` is
  // non-null only when explicitly enabled, so default MHD runs allocate nothing and stay
  // byte-identical.  Stiff (#109) => super-time-stepped, so it does not limit the
  // hyperbolic dt.  The operator owns its own ghost-exchange boundary object so it runs
  // multi-block/MPI/AMR via SyncParabolicGhosts (#108/[A1]).
  bool acond_operator_split = false;
  AnisotropicConductionOperator *pacond_op = nullptr;

  // Cylindrical resistive B_phi diffusion (the -eta B_phi/r^2 curl-curl operator, the
  // "one true cylindrical exception" of ADR-0004), advanced operator-split (RKL2 STS) in
  // the MHD step (#113/[A6], ADR-0004/ADR-0001).  `bphi` is a standalone single-component
  // field (B_phi) the operator diffuses with the cell-centred magnetic diffusivity
  // `eta_resb`; `presb_op` is non-null only when explicitly enabled, so default MHD runs
  // allocate nothing and stay byte-identical.  Stiff (#109) => super-time-stepped, so it
  // does not limit the hyperbolic dt.  The operator owns its own ghost-exchange boundary
  // object so it runs multi-block/MPI/AMR via SyncParabolicGhosts (#108/[A1]), with the
  // antisymmetric axis ghost kept only at the true r=0 domain face.  Like erad_mg,
  // `bphi` IS registered with the AMR regrid machinery (mesh_refinement.cpp /
  // load_balance.cpp, #248), so it survives a dynamic re-refinement.
  bool resb_operator_split = false;
  DvceArray5D<Real> bphi;
  DvceArray4D<Real> eta_resb;
  ResistiveBphiOperator *presb_op = nullptr;

  // #207: per-cell eta(rho,Te) for resb in place of the single constant.  `<mhd>
  // resb_eta_local=true` (requires eos=tabulated_3t) makes RefreshResbEtaLocal() re-fill
  // `eta_resb` from the live u0 (rho + electron energy -> Te, Zbar -> Spitzer with the
  // Lee-More bridge and vacuum floor) once per resb super-step, and switches the
  // operator to the harmonic face mean.  Default off -> byte-identical constant eta.
  bool resb_eta_local = false;
  resistivity::LocalEtaParams resb_eta_params;
  DvceArray5D<Real> resb_eta5;          // refresh scratch (nmb,1,n3,n2,n1)
  DvceArray5D<Real> resb_eta5_coarse;   // coarse scratch for the SMR/AMR exchange
  MeshBoundaryValuesCC *pbval_resb_eta = nullptr;   // eta ghost exchange (1 var)
  void RefreshResbEtaLocal();

  // Couple the standalone resb `bphi` field to the live driven MHD face field `b0.x2f`
  // (#181/[P7a], ADR-0012 gap a).  Without this the `bphi` the operator diffuses is a
  // decoupled scratch field the production `maglif` pgen never fills from -- nor writes
  // back to -- the driven azimuthal `b0.x2f`, so resistivity diffuses a zero field and
  // the implosion is unchanged.  When on, the resb super-step is bracketed by a copy-in
  // (`b0.x2f` -> `bphi`) and a write-back (`bphi` -> `b0.x2f`), so resistivity diffuses
  // the *driving* B_phi.  The write-back updates u0(IEN) by the per-cell field-energy
  // change so e_int is invariant under the swap (#192/[P8], ADR-0015; the pre-#192
  // unchanged-IEN behaviour fed -dB^2/2 into e_int, driving it negative in cold cells
  // and pumping floor energy until the paper-res run ran away).  Gated off by default
  // => byte-identical; only the `maglif` faithful-B1 setup enables it.
  bool resb_couple_b0 = false;

  // Deposit the resistively-DISSIPATED B_phi field energy as Ohmic (Joule) heat on the
  // ELECTRONS (#193, ADR-0015 follow-up).  The #192 write-back above bills only the
  // representation-swap energy 0.5*(b_new^2-b_old^2) to u0(IEN) (so e_int is invariant
  // under the swap) and DROPS the irreversible eta*J^2 heat the resb super-step removed
  // -- one-signed and stabilising, so on the #192 baseline TOTAL energy decreases by
  // exactly that dropped field energy.  When this flag is on, CoupleResbBphiToB0 adds the
  // field energy the SAME resb stencil removed, per cell, to BOTH u0(IEN) (total energy
  // restored => conservation exact by construction) AND the electron internal-energy
  // scalar u0(nmhd) (ADR-0002; ions, recovered by subtraction, stay unchanged).
  // Depositing the operator's OWN magnetic-energy decrease (not an independently
  // discretised eta*J^2) keeps the centering matched to the field-energy drop, so no
  // energy leaks and the #192 energy PUMP is not re-introduced.  Works on the tabulated
  // path (NOT gated is_ideal, unlike OhmicEnergyFlux).  Default off => #192 byte-ident.
  bool resb_deposit_heat = false;

  // Deposit the LOCAL Ohmic heat instead of the per-cell field-energy drop (#280).  The
  // #193 deposit q = 1/2(b_old^2 - b_new^2) is Ohmic heating MINUS the Poynting-flux
  // divergence: right in total, wrong per cell (cells the field diffuses into are
  // cooled).  When on (needs resb_couple_b0 + resb_deposit_heat), the resb super-step
  // also returns the RKL2 stage-weighted mean state and ResistiveBphiOperator::OhmicHeat
  // deposits each face's time-integrated eta_f J_f^2 half to each adjacent cell, so the
  // heat is local and sum V (dE_B + q) = boundary Poynting flux to round-off.
  // Default off => the #193 deposit, byte-identical.
  bool resb_heat_face_split = false;

  // Electron PdV (compression-heating) source on the e_ele scalar (#231, ADR-0002).
  // The 3T formulation transports e_ele as passive scalar 0 (u0(nmhd)) and recovers
  // e_ion by subtraction, but without this source the scalar changes by advection only:
  // electrons receive no compression heating and T_e stays cold through the implosion
  // while every T_e consumer (opacity lookups, EOS-aware conduction/coupling, e_ion =
  // E - e_ele) reads a wrong temperature.  When on, MHDSrcTerms adds the reversible
  // electron share of the compression work, d e_ele/dt = -p_ele div(v)
  // (three_temp::ElectronPdVRate), per stage from the stage primitives; u0(IEN) is
  // never touched, so total energy is conserved by construction and the irreversible
  // (shock) excess still lands on the ions via the subtraction.  Default off =>
  // byte-identical; the maglif faithful-B1 setup enables it.
  bool ele_pdv = false;

  // Whether this module's SrcTerms task calls the user source hook (<problem> user_srcs).
  // The hook is called once per explicit stage, after the RK updates of every module in
  // the task list and before the conserved-variable boundary exchange.  A task list that
  // runs several modules' SrcTerms in one stage (radiation + fluid, ion-neutral) clears
  // this flag on all but the last of them, so the hook is not applied twice per stage.
  bool call_user_srcs = true;

  // Operator-split HED energy sources for the MagLIF benchmarks B5/B6 (srcterms/
  // hed_sources.hpp): the constant-rate laser preheat deposition (#235, Ellison sec.
  // 2.1.3).  Built only when a source block (<preheat>) exists in the input, so default
  // runs allocate nothing, add no task and stay byte-identical.  Applied once per step
  // in "before_timeintegrator" (HEDSourceStep), or with strang_order = 2 half before
  // and half after the hyperbolic update (HEDSourceHalfAfter, #397).
  hed::HEDSources *phed = nullptr;

  // Strang-split orchestration of the coupled timestep (#115/[B2], ADR-0009).  The active
  // stiff operator-split parabolic operators (FLD radiation, anisotropic conduction,
  // resistive B_phi -- built above) are grouped into one CompositeParabolicOperator PER
  // EVOLVED FIELD (operators sharing a field sum their action into one RKL2 super-step;
  // distinct fields get distinct composites), and that composite block is Strang-wrapped
  // around the hyperbolic update as  (1/2 super-step) . hydro . (1/2 super-step): a half
  // super-step in "before_timeintegrator" and the other half in "after_timeintegrator".
  // The per-cell point-implicit matter-radiation emission/absorption coupling is wrapped
  // OUTSIDE the super-step (a half coupling step on each side), so it is NOT inflated by
  // the RKL2 substage count.  Gated on `<mhd> strang_split` (default off => individual
  // full-step operator tasks run as before, byte-identical).  `strang_comps` are owned by
  // MHD; `strang_field_ids` selects which evolved field each composite acts on.
  enum StrangField {SF_ERAD = 0, SF_ERADMG = 1, SF_U0 = 2, SF_BPHI = 3};
  bool strang_split = false;
  // #397: temporal order of the Strang chain's own sub-steps.  1 (default, byte-
  // identical): the coupling half steps (grey/multigroup matter-radiation, e-i exchange)
  // are one backward-Euler solve each and the HED sources run once per step before the
  // hyperbolic update (Lie), so the coupled stack is first order.  2: the coupling half
  // steps are TR-BDF2 (utils/trbdf2.hpp, L-stable, BE fallback where a stage state is not
  // positive) and the HED sources are split symmetrically, [t, t+dt/2] before and
  // [t+dt/2, t+dt] after the hyperbolic update.  Needs strang_split.
  int strang_order = 1;
  std::vector<parabolic::CompositeParabolicOperator*> strang_comps;
  std::vector<int> strang_field_ids;

  // Per-cell point-implicit (backward-Euler) grey matter-radiation coupling (#23 kernel),
  // wrapped outside the super-step by the Strang orchestration above.  Exchanges energy
  // between the grey radiation field `erad` and the gas internal energy (u0 IEN), driving
  // each cell toward radiative equilibrium a*T^4 = E_r while conserving E_r + e_gas
  // exactly (the "species split").  Constant code-unit coefficients (real opacity/EOS-
  // derived coefficients arrive with the IONMIX tables in Phase C); gated on
  // `<mhd> mrad_coupling` (and requires grey FLD).  Default off.
  bool mrad_coupling = false;
  Real mrad_chi_a = 0.0;     // Planck-mean absorption coefficient chi_a [1/length]
  Real mrad_cv = 1.0;        // volumetric heat capacity c_v (e_gas = c_v T)
  Real mrad_arad = 1.0;      // radiation constant a
  Real mrad_clight = 1.0;    // code-unit speed of light c
  bool mrad_eos_aware = false;  // c_v from the tabulated_3t closure (#183/[P7c]) vs const
  // #233 (3T consistency 3/4): the grey exchange is with the ELECTRONS -- solved on T_e
  // with the electron heat capacity, applied to e_ele as well as E.  Default off =>
  // byte-identical (the exchange then lands on the ions by subtraction).
  bool mrad_ele_energy = false;
  // #234 (3T consistency 4/4): point-implicit electron-ion temperature equilibration
  // (Spitzer rate, Lee-More Coulomb log) as an operator-split driver source.  Default
  // off => no change.  eiq_f_ele/ion map species energies onto the 1T code-temperature
  // scale on the ideal EOS (as #232).
  bool eiq_coupling = false;
  eiq::EIQParams eiq_par;
  Real eiq_f_ele = 1.0, eiq_f_ion = 1.0;
  bool mrad_opacity_local = false;  // #204: per-cell Planck chi_a(rho,Te) vs the frozen
                                    //   constant; shares fld_opac_tbl + the unit convs
  // #230: per-cell point-implicit MULTIGROUP matter-radiation coupling (the arrowhead
  // solve of radiation_fld/multigroup_coupling.hpp) wrapped outside the super-step like
  // the grey coupling.  Gated on `<mhd> mgfld_coupling` (needs the multigroup operator
  // and strang_split).  Default off => no change.  The per-group Planck extinction
  // chi_P,g = rho_bg kappa_P,g(rho_bg, T_bg) is frozen at the operator's background, like
  // its transport chi_g (per-cell chi_g is #217).
  bool mgfld_coupling = false;
  bool mgfld_ele_energy = false;  // exchange with the electrons (e_ele and E) vs e_gas
  bool mgfld_eos_aware = false;   // tabulated_3t electron closure (no linearisation)
  Real mgfld_cv = 1.0;            // ideal: volumetric heat capacity (e = c_v T)
  Real mgfld_arad = 1.0;          // radiation constant a
  // #287 item 3: derive mgfld_c_light, mgfld_arad, mgfld_kboltz from <units> (T in eV)
  bool mgfld_constants_from_units = false;
  Real mgfld_kboltz = 1.0;        // x_g = eps_g/(kboltz T): group-bound energy per T unit
  DvceArray1D<Real> mg_cpl_bounds;  // group photon-energy bounds [ngroups+1]
  DvceArray1D<Real> mg_cpl_chi;     // per-group Planck extinction chi_P,g [1/length]

  // following only used for time-evolving flow
  DvceArray5D<Real> u1;       // conserved variables, second register
  DvceFaceFld4D<Real> b1;     // face-centered magnetic fields, second register
  DvceFaceFld5D<Real> uflx;   // fluxes of conserved quantities on cell faces
  DvceEdgeFld4D<Real> efld;   // edge-centered electric fields (fluxes of B)
  // temporary variables used to store face-centered electric fields returned by RS
  DvceArray4D<Real> e3x1, e2x1;
  DvceArray4D<Real> e1x2, e3x2;
  DvceArray4D<Real> e2x3, e1x3;
  Real dtnew;

  // following used for time derivatives in computation of jcon
  bool wbcc_saved = false;
  DvceArray5D<Real> wsaved;
  DvceArray5D<Real> bccsaved;

  // following used for FOFC algorithm
  DvceArray4D<bool> fofc;  // flag for each cell to indicate if FOFC is needed
  bool use_fofc = false;   // flag to enable FOFC

  // container to hold names of TaskIDs
  MHDTaskIDs id;

  // functions...
  void SetSaveWBcc();
  void AssembleMHDTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);
  // ...in "before_timeintegrator" task list
  TaskStatus SaveMHDState(Driver *d, int stage);
  // ...in "before_timeintegrator" list (operator-split grey FLD radiation, #110/[A3])
  TaskStatus OperatorSplitFLD(Driver *d, int stage);
  // ...in "before_timeintegrator" list (operator-split multigroup FLD, #111/[A4])
  TaskStatus OperatorSplitMultigroupFLD(Driver *d, int stage);
  // ...in "before_timeintegrator" list (operator-split anisotropic conduction, #112/[A5])
  TaskStatus OperatorSplitAnisoConduction(Driver *d, int stage);
  // ...in "before_timeintegrator" list (operator-split cylindrical resistive B_phi, #113)
  TaskStatus OperatorSplitResistiveBphi(Driver *d, int stage);
  // Copy-in / write-back coupling the resb `bphi` to the driven `b0.x2f` (#181/[P7a],
  // ADR-0012 gap a).  No-ops unless `resb_couple_b0` is on (only the maglif faithful-B1
  // setup enables it); bracket every resb super-step so resistivity diffuses the live
  // driven azimuthal field rather than a decoupled scratch field.
  void CoupleResbBphiFromB0();   // b0.x2f -> bphi  (copy-in,   before the super-step)
  void CoupleResbBphiToB0();     // bphi   -> b0.x2f (write-back, after the super-step)
  // #280: write-back depositing the given per-cell heat (OhmicHeat) instead of the
  // field-energy drop; an empty view means the #193 deposit.
  void CoupleResbBphiToB0(const DvceArray4D<Real> &qheat);
  // One resb super-step of `op` (presb_op on the Lie path, its Strang composite) over
  // dt with the copy-in / eta refresh / write-back bracket; shared by both paths.
  void ResbSuperstep(const parabolic::ParabolicIntegrator &integ,
                     parabolic::ParabolicOperator &op, Real dt);
  // Strang orchestration (#115/[B2]): a HALF parabolic super-step over each per-field
  // composite (in BOTH "before_" and "after_timeintegrator"), and the matter-radiation
  // point-implicit coupling HALF step (outside the super-step).
  TaskStatus StrangParabolicHalf(Driver *d, int stage);
  TaskStatus MatterRadCouplingHalf(Driver *d, int stage);
  TaskStatus MatterRadCouplingMGHalf(Driver *d, int stage);  // #230, Strang half step
  void MatterRadCouplingMGTRBDF2(const Real half_dt);   // #397, strang_order = 2
  void InitMGCouplingChi(const opacity::MultigroupOpacity &table, Real rho_bg,
                         Real te_bg);
  TaskStatus EIEquilibrationHalf(Driver *d, int stage);   // #234, Strang half step
  TaskStatus EIEquilibrationFull(Driver *d, int stage);   // #234, Lie full step
  void ApplyEIEquilibration(const Real dt);
  // ...in "before_timeintegrator" list (HED energy sources: preheat #235)
  TaskStatus HEDSourceStep(Driver *d, int stage);
  TaskStatus HEDSourceHalfAfter(Driver *d, int stage);  // #397, strang_order = 2
  TaskStatus RefreshPrimAfterSplit(Driver *d, int stage);   // #287
  // ...in "before_stagen_tl" task list
  TaskStatus InitRecv(Driver *d, int stage);
  // ...in "stagen_tl" task list
  TaskStatus CopyCons(Driver *d, int stage);
  TaskStatus Fluxes(Driver *d, int stage);
  TaskStatus SendFlux(Driver *d, int stage);
  TaskStatus RecvFlux(Driver *d, int stage);
  TaskStatus RKUpdate(Driver *d, int stage);
  TaskStatus MHDSrcTerms(Driver *d, int stage);
  // Electron PdV (compression-heating) source on the e_ele scalar (#231, ADR-0002),
  // called per stage from MHDSrcTerms when the <mhd> ele_pdv gate is on.
  void AddElectronPdVSource(const Real bdt);
  TaskStatus SendU_OA(Driver *d, int stage);
  TaskStatus RecvU_OA(Driver *d, int stage);
  TaskStatus RestrictU(Driver *d, int stage);
  TaskStatus SendU(Driver *d, int stage);
  TaskStatus RecvU(Driver *d, int stage);
  TaskStatus SendU_Shr(Driver *d, int stage);
  TaskStatus RecvU_Shr(Driver *d, int stage);
  TaskStatus CornerE(Driver *d, int stage);
  TaskStatus EFieldSrc(Driver *d, int stage);
  TaskStatus SendE(Driver *d, int stage);
  TaskStatus RecvE(Driver *d, int stage);
  TaskStatus CT(Driver *d, int stage);
  TaskStatus SendB_OA(Driver *d, int stage);
  TaskStatus RecvB_OA(Driver *d, int stage);
  TaskStatus RestrictB(Driver *d, int stage);
  TaskStatus SendB(Driver *d, int stage);
  TaskStatus RecvB(Driver *d, int stage);
  TaskStatus SendB_Shr(Driver *d, int stage);
  TaskStatus RecvB_Shr(Driver *d, int stage);
  TaskStatus ApplyPhysicalBCs(Driver* pdrive, int stage);
  TaskStatus Prolongate(Driver* pdrive, int stage);
  TaskStatus ConToPrim(Driver *d, int stage);
  TaskStatus NewTimeStep(Driver *d, int stage);
  // ...in "after_stagen_tl" task list
  TaskStatus ClearSend(Driver *d, int stage);
  TaskStatus ClearRecv(Driver *d, int stage);  // also in Driver::Initialize

  // CalculateFluxes function templated over Riemann Solvers
  template <MHD_RSolver T>
  void CalculateFluxes(Driver *d, int stage);

  // first-order flux correction
  void FOFC(Driver *d, int stage);

  DvceArray5D<Real> utest, bcctest;  // scratch arrays for FOFC

 private:
  MeshBlockPack* pmy_pack;   // ptr to MeshBlockPack containing this MHD
  // temporary variables used to store face-centered electric fields returned by RS
  DvceArray4D<Real> e1_cc, e2_cc, e3_cc;
};

} // namespace mhd
#endif // MHD_MHD_HPP_
