"""
(r,z) check of the grey FLD, anisotropic conduction and alpha-diffusion operators on the
GPU (#427).

Same pgen, deck and gates as test_unit_rz_parabolic_ops_cpu.py, built with CUDA in its
own build directory, so every ghost fill, flux and divergence kernel of the three
operators runs on the device: the single-run checks at 32^2 (binding in C++: the pure
axial modes equal the coefficient times the DCT-II eigenvalue, the alpha sentinels in
the neighbouring components survive bit for bit, axisymmetric = true/false give
bit-identical alpha actions) and the second-order convergence over 32, 64, 128.  Set
ATHENAK_GPU_ARCH / ATHENAK_NVCC_WRAPPER to override the default Ampere build.

Oracle: Layer 1 -- analytic.  As test_unit_rz_parabolic_ops_cpu.py: J0'' + J0'/r = -J0
(Abramowitz & Stegun 1964, 9.1.1) and the DCT-II eigenvalue (Strang 1999, SIAM Rev. 41,
135); the sentinel is an exact memory-safety identity.

GPU-only (``_gpu`` suffix): auto-collected by run_test_suite.py --gpu.
"""

import os

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_rz_parabolic_ops_cpu as cpu

BUILD = cpu._NAME + "_gpu"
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


def test_rz_parabolic_ops_gpu():
    """CUDA build: single-run checks at 32^2, then the convergence gates."""
    build_dir = testutils.unit_build_dir(BUILD)
    repo_root = testutils._repo_root()
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake"] + GPU_FLAGS + ["-D", f"PROBLEM=unit_tests/{cpu._NAME}",
                                     "-B", build_dir]), "CMake (CUDA) configuration"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "CUDA build"
    finally:
        os.chdir(original_dir)
    exe = os.path.join(build_dir, "src", "athena")
    assert testutils.run_command([exe, "-i", cpu._deck()]), (
        f"{cpu._NAME} reported a failing check on the GPU (see test log)")
    failures = cpu.check_convergence(exe)
    assert not failures, "; ".join(failures)
