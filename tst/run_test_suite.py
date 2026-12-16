#!/usr/bin/env python

"""
Script to run automatic test suite.

Usage: From this directory, call this script with python:
      python run_test_suite.py ARGS [ARGS]

Notes:
  - Mandatory arguments specify whether to run tests on CPU, CPU+MPI, or GPU
  - Additional optional arguments for cmake can be supplied (e.g. to build on GPUs)
  - Requires Python 2.7+. (compliant with Python 3)
  - This file does not need to be modified when adding new scripts.
  - To add a new script, create a new .py file in a /test_suite/ subdirectory.
  - Scripts that run tests on CPU must have '_cpu' in name
  - Scripts that run tests on CPU with MPI must have '_mpicpu' in name
  - Scripts that run tests on GPU must have '_gpu' in name
  - For more information, check online automatic testing wiki page.
"""
import os
import sys
import pytest
import argparse
import test_suite.testutils as testutils

sys.path.append("../tst/test_suite")

# Remove the log file at the beginning of the script
LOG_FILE_PATH = os.path.abspath("../tst/test_log.txt")
if os.path.exists(LOG_FILE_PATH):
    os.remove(LOG_FILE_PATH)
else:
    print(f"Log file {LOG_FILE_PATH} does not exist, nothing to remove.")


def cmake_flags(args, flags):
    """Process command line arguments and return cmake flags."""
    if args:
        for arg in args:
            flags += arg.split(" ")
    return flags


def test(args):
    """Run pytest with given arguments."""
    exit_code = pytest.main(args)
    if exit_code != 0:
        sys.exit(exit_code)


# Set up argument parser
parser = argparse.ArgumentParser(description="Run AthenaK test suite.")
parser.add_argument(
    "--style", action="store_true", help="check source code conforms to style guide."
)
parser.add_argument(
    "--cpu", nargs="*", help="Run test on CPU. Can add optional cmake arguments."
)
parser.add_argument(
    "--mpicpu",
    nargs="*",
    help="Run test on CPU with MPI. Can add additional cmake arguments.",
)
parser.add_argument(
    "--gpu", nargs="*", help="Run test on GPU. Can add optional cmake arguments."
)
parser.add_argument("--test", type=str, help="Run a specific test by name.")
parser.add_argument(
    "--fast",
    action="store_true",
    help="Fast CI tier (#250): exclude tests marked 'heavy' (long simulations). "
    "The weekly heavy-ci workflow runs the full suite without this flag.",
)
parser.add_argument(
    "-n",
    "--workers",
    type=int,
    default=0,
    help="Run the CPU tier's tests in N parallel pytest-xdist workers (#275; needs "
    "pytest-xdist). Each worker gets its own run dir (tst/build/src__gwN) and pgen/"
    "unit-test build dirs, a test file stays on one worker (--dist loadfile), and the "
    "scorecard rows of all workers are merged before the #228 ratchet runs. "
    "0 (default) = serial.",
)


args = parser.parse_args()
status = True
for arg in vars(args):
    status *= getattr(args, arg) is None
if status:
    print("No target device (CPU/GPU) specified.")
    print(parser.format_help())
    sys.exit(1)

# Run tests based on arguments
if args.style:
    test(["test_suite/style"])

original_dir = os.getcwd()
tests = "test_suite/"

if args.test is not None:
    tests = args.test
    for suffix in ["cpu", "mpicpu", "gpu"]:
        if "_" + suffix in tests:
            if getattr(args, suffix) is None:
                setattr(args, suffix, [])
        else:
            setattr(args, suffix, None)

    if "_cpu" not in tests and "_mpicpu" not in tests and "_gpu" not in tests:
        print(
            "Invalid test name. Please ensure it contains '_cpu', '_mpicpu', or '_gpu'."
        )
        sys.exit(1)

tests = os.path.abspath(tests)

# --fast excludes the `heavy`-marked long simulations (see test_suite/conftest.py,
# #250); --durations surfaces the slowest tests in every log so the tier list stays
# honest as the suite grows.
extra = ["--durations=25"] + (["-m", "not heavy"] if args.fast else [])
# -n applies to the CPU tier only: each MPI test already launches several ranks and the
# GPU tests share one device, so parallel workers there would oversubscribe.
if args.workers < 0:
    print("--workers must be >= 0")
    sys.exit(1)
xdist = ["-n", str(args.workers), "--dist", "loadfile"] if args.workers > 0 else []

if args.cpu is not None:
    testutils.clean_make(flags=cmake_flags(args.cpu, []))
    test([tests, "-k", "_cpu"] + extra + xdist)  # run all scripts with _cpu in name

if args.mpicpu is not None:
    testutils.clean_make(flags=cmake_flags(args.mpicpu, ["-D", "Athena_ENABLE_MPI=ON"]))
    test([tests, "-k", "_mpicpu"] + extra)  # run all scripts with _mpicpu in name

if args.gpu is not None:
    testutils.clean_make(flags=cmake_flags(args.gpu, ["-D", "Kokkos_ENABLE_CUDA=On"]))
    test([tests, "-k", "_gpu"] + extra)  # run all scripts with _gpu in name

os.chdir(original_dir)
testutils.clean()
