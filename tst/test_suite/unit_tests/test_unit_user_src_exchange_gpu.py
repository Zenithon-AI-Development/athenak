"""
User source-hook contract on the GPU: once per RK stage, after every module's RK
update, before the boundary exchange.

Same pgen and checks as test_unit_user_src_exchange_cpu.py, built with CUDA in its own
build directory (the hook's body force, the reductions and every task-list path run as
device kernels).  Set ATHENAK_GPU_ARCH / ATHENAK_NVCC_WRAPPER to override the default
Ampere build.

Oracle: Layer 1 -- analytic. The g0 momentum budget P_x(T) - P_x(0) = g0 M T;
decomposition invariance is a self-consistency check on top.
See user_src_exchange_common.py.

GPU-only (``_gpu`` suffix): auto-collected by run_test_suite.py --gpu.
"""

import os

import pytest

import test_suite.testutils as testutils
from test_suite.unit_tests import user_src_exchange_common as common

BUILD = common.NAME + "_gpu"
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


def _build():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(BUILD)
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake"] + GPU_FLAGS + ["-D", f"PROBLEM=unit_tests/{common.NAME}",
                                     "-B", build_dir]), "CMake (CUDA) configuration"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "CUDA build"
    finally:
        os.chdir(original_dir)
    return os.path.join(build_dir, "src", "athena")


def _run(exe, fluid, nblocks, tag, extra=None):
    fp = common.fp_path(tag, BUILD)
    assert testutils.run_command(
        [exe, "-i", common.input_path(fluid)] + common.leg_args(nblocks, fp, extra)), \
        f"{tag}: the pgen reported a failing check on the GPU (see test log)"
    return fp


@pytest.mark.parametrize("fluid", list(common.INPUTS))
def test_contract_gpu(fluid):
    """Momentum budget; 4 and 16 blocks match 1 block to round-off (GPU)."""
    exe = _build()
    _run(exe, fluid, 4, f"{fluid}_budget_b4", common.BUDGET)
    ref = _run(exe, fluid, 1, f"{fluid}_b1")
    for nb in (4, 16):
        fp = _run(exe, fluid, nb, f"{fluid}_b{nb}")
        common.assert_same(ref, fp, f"{fluid} {nb} blocks vs 1 block (GPU)")
