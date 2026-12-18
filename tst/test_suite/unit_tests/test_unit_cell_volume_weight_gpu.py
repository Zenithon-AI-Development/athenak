"""
OutputErrors L1 norms and the pdf output use the true cell volume, on the GPU (#405).

Same pgen, decks and closed-form checks as test_unit_cell_volume_weight_cpu.py, built
with CUDA so the OutputErrors reductions and the pdf scatter kernel (ActiveCellVolume
inside the Kokkos lambdas) run on the device.  Set ATHENAK_GPU_ARCH /
ATHENAK_NVCC_WRAPPER to override the default Ampere build.

Oracle: Layer 1 -- analytic.  Closed forms: test_unit_cell_volume_weight_cpu.expected.

GPU-only (``_gpu`` suffix): auto-collected by run_test_suite.py --gpu.
"""

import os

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_cell_volume_weight_cpu as base

GPU_ARCH = os.environ.get("ATHENAK_GPU_ARCH", "Kokkos_ARCH_AMPERE80")
NVCC_WRAPPER = os.environ.get(
    "ATHENAK_NVCC_WRAPPER",
    os.path.join(testutils._repo_root(), "kokkos", "bin", "nvcc_wrapper"),
)
GPU_FLAGS = [
    "-D", "Kokkos_ENABLE_CUDA=On",
    "-D", f"{GPU_ARCH}=On",
    "-D", f"CMAKE_CXX_COMPILER={NVCC_WRAPPER}",
]


def test_run_gpu():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(base.NAME + "_gpu")
    run_dir = os.path.join(build_dir, "src")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake"] + GPU_FLAGS + ["-D", f"PROBLEM=unit_tests/{base.NAME}",
                                     "-B", build_dir]), "CMake (CUDA) configuration"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "CUDA build"
        for leg in ("hydro_cyl", "mhd_rz_amr", "mhd_rz", "mhd_rz_iso", "hydro_cart"):
            deck = base.LEGS[leg]["deck"]
            base.clear(run_dir, deck)
            assert testutils.run_command(
                ["./athena", "-i", base.deck_path(deck)] + base.leg_args(leg)), \
                f"{leg} failed on the GPU (see test log)"
            base.check(run_dir, leg)
    finally:
        os.chdir(original_dir)
