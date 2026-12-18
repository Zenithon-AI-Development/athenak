"""
Temporal order of the #397 second-order Strang sub-steps on the GPU.

Same legs and gates as test_verify_strang_order_cpu.py (see its docstring for the method,
the oracle and the theory), built with CUDA in separate build directories, so the TR-BDF2
kernels (grey, multigroup, e-i; utils/trbdf2.hpp) and the symmetric HED split run as
device code.  Set ATHENAK_GPU_ARCH / ATHENAK_NVCC_WRAPPER to override the Ampere build.

Oracle: Layer 2 -- self-consistency.  A control run at dt/8; the expected order 2
comes from the TR-BDF2 order (Bank et al. 1985, Hosea & Shampine 1996) and Strang
(1968); plus the L-stability and conservation checks of coupling_order_test.
Anchors: test_verify_strang_order_cpu.py, test_unit_rkl2_sts_cpu.py.

GPU-only (``_gpu`` suffix): auto-collected by run_test_suite.py --gpu.
"""

import glob
import os
import subprocess

import numpy as np

import test_suite.testutils as testutils
from test_suite.unit_tests import test_verify_strang_order_cpu as cpu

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
_REPO = testutils._repo_root()


def _build(problem):
    """CUDA build of PROBLEM=<problem> in its own directory; returns the binary."""
    build_dir = testutils.unit_build_dir(problem.replace("/", "_") + "_gpu")
    original_dir = os.getcwd()
    try:
        os.chdir(_REPO)
        assert testutils.run_command(
            ["cmake"] + GPU_FLAGS + ["-D", f"PROBLEM={problem}", "-B", build_dir]
        ), "CMake (CUDA) configuration"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "CUDA build"
    finally:
        os.chdir(original_dir)
    return os.path.join(build_dir, "src", "athena")


def _tab_run(exe, deck, outdir, args):
    os.makedirs(outdir, exist_ok=True)
    out = subprocess.run(
        [exe, "-i", deck, "-d", outdir] + args,
        capture_output=True, text=True, errors="replace", check=False,
    )
    assert out.returncode == 0, f"GPU run failed:\n{out.stdout[-2000:]}"
    files = sorted(glob.glob(os.path.join(outdir, "tab", "*.00001.tab")))
    assert files, f"no final tab output in {outdir}"
    return np.loadtxt(files[-1])


def _split_orders(exe, deck, tag, cols, extra):
    cfls = [0.4, 0.2, 0.1, 0.05]
    base = os.path.join(os.path.dirname(exe), "strang_order_gpu", tag)
    ref = _tab_run(exe, deck, base + "_ref", [f"time/cfl_number={cfls[-1] / 8.0}"]
                   + extra)
    runs = [_tab_run(exe, deck, f"{base}_{c}", [f"time/cfl_number={c}"] + extra)
            for c in cfls]
    errs, p = cpu._orders(runs, ref, cols)
    print(f"### strang_order_gpu {tag} errors=\n{errs}\n orders=\n{p}")
    assert np.all(errs > 0.0)
    return p


def test_mrad_trbdf2_gpu():
    """hydro + grey FLD + TR-BDF2 grey coupling, Strang: p > 1.5 on the GPU."""
    exe = _build("unit_tests/strang_coupling_test")
    p = _split_orders(exe, cpu._MR_DECK, "mrad2", [3, 4, 7], ["mhd/strang_order=2"])
    assert np.all(p > cpu._ORDER_SPLIT), f"orders {p}"


def test_preheat_symmetric_gpu():
    """cyl_zpinch + preheat, symmetric HED split: p > 1.5 on the GPU."""
    exe = _build("cyl_zpinch")
    p = _split_orders(exe, cpu._PH_DECK, "preheat2", [3, 4, 7, 9],
                      ["mhd/strang_order=2"])
    assert np.all(p > cpu._ORDER_SPLIT), f"orders {p}"


def test_exchange_trbdf2_gpu():
    """e-i exchange and multigroup coupling (tabulated legs): TR-BDF2 p > 1.5."""
    for leg, name in (("eiq_tab", "ei_equil_test"), ("mgfld_tab", "mgfld_coupling_test")):
        exe = _build(f"unit_tests/{name}")
        cpu._check_ode(leg, 2, exe=exe)


def test_grey_table_gpu():
    """Grey half step, tabulated + opacity-local: order 2 and the stiff step."""
    exe = _build("unit_tests/coupling_order_test")
    deck = os.path.join(_REPO, "inputs", "unit_tests", "coupling_order_test.athinput")
    for args in (
        ["mhd/mrad_ele_energy=true", "problem/expect=2"],
        ["mhd/mrad_ele_energy=false", "problem/expect=2"],
        ["mhd/mrad_ele_energy=true", "problem/check=stiff"],
    ):
        assert testutils.run_command(
            [exe, "-i", deck, f"mhd/eos_table={cpu._TABLE}", "mhd/strang_order=2"]
            + args
        ), f"coupling_order_test {args} failed on the GPU"
