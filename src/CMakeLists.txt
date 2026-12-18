#=========================================================================================
# AthenaXXX astrophysical plasma code
# Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
# Licensed under the 3-clause BSD License (the "LICENSE")
#=========================================================================================

# list of files to be compiled into executable name
add_executable(
    athena
        main.cpp
        globals.cpp
        parameter_input.cpp

        bvals/bvals.cpp
        bvals/buffs_cc.cpp
        bvals/buffs_fc.cpp
        bvals/bvals_cc.cpp
        bvals/bvals_fc.cpp
        bvals/bvals_part.cpp
        bvals/bvals_tasks.cpp
        bvals/flux_correct_cc.cpp
        bvals/flux_correct_fc.cpp
        bvals/prolongation.cpp
        bvals/prolong_prims.cpp
        bvals/physics/hydro_bcs.cpp
        bvals/physics/bfield_bcs.cpp
        bvals/physics/radiation_bcs.cpp
        bvals/physics/z4c_bcs.cpp

        coordinates/adm.cpp
        coordinates/coordinates.cpp
        coordinates/excision.cpp

        diffusion/aniso_conduction_operator.cpp
        diffusion/conduction.cpp
        diffusion/conduction_operator.cpp
        diffusion/resistive_bphi_operator.cpp
        diffusion/resistivity.cpp
        diffusion/viscosity.cpp

        driver/composite_parabolic_operator.cpp
        driver/driver.cpp
        driver/implicit_diffusion.cpp
        driver/implicit_mg.cpp

        dyn_grmhd/dyn_grmhd.cpp
        dyn_grmhd/dyn_grmhd_fluxes.cpp
        dyn_grmhd/dyn_grmhd_fofc.cpp

        eos/eos.cpp
        eos/ideal_hyd.cpp
        eos/ideal_mhd.cpp
        eos/tabulated_mhd.cpp
        eos/isothermal_hyd.cpp
        eos/isothermal_mhd.cpp
        eos/ideal_srhyd.cpp
        eos/ideal_grhyd.cpp
        eos/ideal_srmhd.cpp
        eos/ideal_grmhd.cpp
        eos/noop_dyngrmhd.cpp
        eos/primitive-solver/eos_compose.cpp
        eos/primitive-solver/eos_hybrid.cpp
        eos/primitive-solver/piecewise_polytrope.cpp
        eos/primitive-solver/unit_system.cpp

        geodesic-grid/geodesic_grid.cpp
        geodesic-grid/spherical_grid.cpp
        geodesic-grid/gauss_legendre.cpp

        hydro/hydro.cpp
        hydro/hydro_fluxes.cpp
        hydro/hydro_fofc.cpp
        hydro/hydro_newdt.cpp
        hydro/hydro_tasks.cpp
        hydro/hydro_update.cpp

        ion-neutral/ion-neutral.cpp
        ion-neutral/ion-neutral_tasks.cpp

        mesh/build_tree.cpp
        mesh/load_balance.cpp
        mesh/mesh.cpp
        mesh/meshblock.cpp
        mesh/meshblock_pack.cpp
        mesh/meshblock_tree.cpp
        mesh/mesh_refinement.cpp
        mesh/refinement_criteria.cpp

        mhd/mhd.cpp
        mhd/mhd_corner_e.cpp
        mhd/mhd_ct.cpp
        mhd/mhd_fluxes.cpp
        mhd/mhd_fofc.cpp
        mhd/mhd_newdt.cpp
        mhd/mhd_tasks.cpp
        mhd/mhd_update.cpp

        outputs/io_wrapper.cpp
        outputs/outputs.cpp
        outputs/basetype_output.cpp
        outputs/cartgrid.cpp
        outputs/derived_variables.cpp
        outputs/binary.cpp
        outputs/eventlog.cpp
        outputs/formatted_table.cpp
        outputs/history.cpp
        outputs/restart.cpp
        outputs/spherical_surface.cpp
        outputs/coarsened_binary.cpp
        outputs/track_prtcl.cpp
        outputs/vtk_mesh.cpp
        outputs/vtk_prtcl.cpp

        particles/particles.cpp
        particles/particles_pushers.cpp
        particles/particles_tasks.cpp
        outputs/pdf.cpp

        pgen/pgen.cpp
        pgen/tests/advection.cpp
        pgen/tests/collapse.cpp
        pgen/tests/cpaw.cpp
        pgen/tests/cshock.cpp
        pgen/tests/diffusion.cpp
        pgen/tests/gr_bondi.cpp
        pgen/tests/gr_monopole.cpp
        pgen/tests/linear_wave.cpp
        pgen/tests/lw_implode.cpp
        pgen/tests/orszag_tang.cpp
        pgen/tests/mri3d.cpp
        pgen/tests/shock_tube.cpp
        pgen/tests/shwave.cpp
        pgen/tests/rad_beam.cpp
        pgen/tests/rad_linear_wave.cpp
        pgen/tests/z4c_boosted_puncture.cpp
        pgen/tests/z4c_linear_wave.cpp

        radiation/radiation.cpp
        radiation/radiation_fluxes.cpp
        radiation/radiation_newdt.cpp
        radiation/radiation_source.cpp
        radiation/radiation_tasks.cpp
        radiation/radiation_tetrad.cpp
        radiation/radiation_update.cpp

        radiation_fld/fld_grey_operator.cpp
        radiation_fld/fld_multigroup_operator.cpp

        shearing_box/orbital_advection.cpp
        shearing_box/orbital_advection_cc.cpp
        shearing_box/orbital_advection_fc.cpp
        shearing_box/orbital_advection_tasks.cpp
        shearing_box/shearing_box.cpp
        shearing_box/shearing_box_cc.cpp
        shearing_box/shearing_box_fc.cpp
        shearing_box/shearing_box_srcterms.cpp
        shearing_box/shearing_box_tasks.cpp

        srcterms/hed_sources.cpp
        srcterms/alpha_operator.cpp
        srcterms/srcterms.cpp
        srcterms/srcterms_newdt.cpp
        srcterms/turb_driver.cpp

        tasklist/numerical_relativity.cpp

        units/units.cpp
        utils/change_rundir.cpp
        utils/derived_vars.cpp
        utils/show_config.cpp
        utils/lagrange_interpolator.cpp
        utils/tov/tov.cpp
        utils/tr_table.cpp
        utils/cart_grid.cpp
        utils/spherical_surface.cpp

        z4c/compact_object_tracker.cpp
        z4c/horizon_dump.cpp
        z4c/tmunu.cpp
        z4c/z4c.cpp
        z4c/z4c_adm.cpp
        z4c/z4c_calcrhs.cpp
        z4c/z4c_newdt.cpp
        z4c/z4c_tasks.cpp
        z4c/z4c_update.cpp
        z4c/z4c_gauge.cpp
        z4c/z4c_Sbc.cpp
        z4c/z4c_calculate_weyl_scalars.cpp
        z4c/z4c_wave_extr.cpp
        z4c/z4c_amr.cpp
        z4c/cce/cce.cpp
)

# custom problem generator to be included in compile
# specify on command line using '-D PROBLEM=file' where 'file' is name of file in
# pgen/ directory (not including .cpp extension)

if (NOT ${PROBLEM} STREQUAL "built_in_pgens")
  target_sources(athena
      PRIVATE
          pgen/${PROBLEM}.cpp
  )
endif()

# The pgen-identity macros are deliberately NOT in config.hpp: baking them into the
# global config header invalidates every translation unit on a `-D PROBLEM=...` change,
# so each per-test pgen build in CI recompiled the whole tree (~2 min apiece, #250).
# Only these two translation units consume them, so they are injected per-source and a
# PROBLEM switch recompiles just these (plus the pgen file itself) and relinks.
set_source_files_properties(pgen/pgen.cpp utils/show_config.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "PROBLEM_GENERATOR=\"${PROBLEM}\";USER_PROBLEM_ENABLED=${USER_PROBLEM_ENABLED}"
)

# enable include of header files with /src/ as root of path
target_include_directories(athena PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

#------ compiler warning flags (AthenaK sources only, never Kokkos) ----------------------
# Apply -Wall -Wextra to AthenaK's own translation units via target_compile_options, which
# does NOT propagate to the Kokkos sources (built as a separate target). These are
# warnings, not errors, so the existing tree still builds. CI builds with this default
# (no -Werror) and feeds the warning log to .github/scripts/check_new_warnings.py, which
# fails only when a warning lands on a line the PR changed -- so the existing tree stays
# buildable while new/changed code is held warning-clean. Athena_ENABLE_WERROR is a hard
# global knob kept for the day the whole tree is clean; do not enable it in CI yet.
# Gate on a GNU/Clang host compiler so an nvcc/MSVC host pass is left untouched.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(athena PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall>
      $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
  if (Athena_ENABLE_WERROR)
    target_compile_options(athena PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
  endif()
endif()
