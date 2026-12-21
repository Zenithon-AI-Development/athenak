"""
Shared restart round-trip helpers for the MagLIF restart tests (#447).

A run is dumped to a restart file at cycle N and continued to cycle N+K; a second run
restarts from the cycle-N file and also runs to N+K.  The restarted run must be the
uninterrupted run, bit for bit:

  * the cycle-(N+K) restart data are byte-identical: time, dt, cycle, the MeshBlock
    list and costs, the HED/problem-generator records and every cell of u0 and b0,
    ghost zones included (the RegionIndcs header structs are skipped: their coarse
    entries are not set on a uniform mesh, so they hold whatever the memory held);
  * every diagnostic line "cycle= time= dt=" after the restart is equal as a string;
  * every history row after the restart (circuit columns I, V_C, V_load, flux) is equal
    as a string.

Used by test_verify_maglif_restart_{cpu,mpicpu,gpu}.py.  Helper (not a ``test_*``
module, so pytest does not collect it directly).
"""

import gzip
import os
import re
import shutil
import subprocess

import test_suite.testutils as testutils

REPO = testutils._repo_root()
TABLE = os.path.join(REPO, "inputs", "ionmix", "al-imx-004.cn4")
TRACE = os.path.join(REPO, "tst", "inputs", "z2173_current.dat")
B1_DECK = os.path.join(REPO, "tst", "inputs", "maglif_b1_sinars.athinput")
CIRCUIT_DECK = os.path.join(REPO, "tst", "inputs", "maglif_circuit.athinput")

# B1 (mode A: the tabulated z2173 trace in SI units) on a small (r,z) grid: 48 x 16
# zones in 4 MeshBlocks.  Dumped at cycle 60 (t = 15.6 ns: the drive is already on, so
# a wrong restart current shows at once).
B1_ARGS = [
    f"mhd/eos_table={TABLE}", f"problem/current_file={TRACE}",
    "mesh/nx1=48", "mesh/nx2=1", "mesh/nx3=16",
    "meshblock/nx1=24", "meshblock/nx2=1", "meshblock/nx3=8",
    "output1/dt=1000", "output2/dt=0.5",
]
B1_CYCLES = (60, 20)

# The circuit deck (ideal EOS, 1-D radial, 128 zones) in 4 MeshBlocks, for all three
# drive modes; no operator split, so the stage-1 ghosts of the step after the dump are
# the ones the BC filled in the step before it (the #447 ghost replay is exercised).
CIRCUIT_ARGS = ["meshblock/nx1=32", "time/ndiag=1", "output1/dt=0.0005"]
CIRCUIT_CYCLES = (150, 50)
MODES = ("driven", "voltage_rlc", "coupled_circuit")

# The (r,z) SMR liner deck (80 MeshBlocks on 2 levels; mode A, constant current): the
# coarse/fine ghost exchange and the coarse physical BCs are refilled on the restart.
SMR_DECK = os.path.join(REPO, "tst", "inputs", "maglif_rz_smr.athinput")
SMR_CYCLES = (60, 30)

# The coupled-stack smoke deck (mode A; Strang-split FLD + anisotropic conduction and the
# matter-radiation coupling, 2 MeshBlocks): the Strang second halves change u0 after the
# modules computed dtnew, so the restart must take the physics dt limit from the file.
STRANG_DECK = os.path.join(REPO, "tst", "inputs", "maglif_smoke.athinput")
STRANG_CYCLES = (40, 20)

# The (r,z) AMR liner deck (2 levels, adaptive; mode A, constant current), #449.  A
# restart keeps the ghost zones of the file (at coarse/fine faces the uninterrupted run's
# prolonged ghosts depend on the coarse neighbour's ghosts of the previous stage, which a
# refill cannot rebuild) and the floored w0(IEN) (the pressure floor fires in this deck).
# Dumped at cycle 100 (no regrid for 60 cycles after) and at cycle 801 (the AMR check
# right after the dump derefines two families of 4 MeshBlocks; the derefined parents
# take the coarse_b0 faces shared with a coarser neighbour, which the restart rebuilds).
AMR_DECK = os.path.join(REPO, "tst", "inputs", "maglif_rz_amr.athinput")
AMR_CYCLES = (100, 60)
AMR_DEREF_CYCLES = (801, 40)


def strang_amr_deck(rundir):
    """The AMR deck with the Strang matter-radiation stack of maglif_smoke (#451): the
    AMR check right after the dump at cycle 738 derefines MeshBlocks whose u0 the Strang
    second halves changed after the last restriction."""
    import test_suite.cylindrical.amr_deref_conservation as dc
    with open(AMR_DECK) as f:
        text = f.read()
    anchor = "pfloor      = 1.0e-6"
    assert anchor in text
    path = os.path.join(rundir, "rst449_amr_strang_src.athinput")
    with open(path, "w") as f:
        f.write(text.replace(anchor, anchor + "\n" + dc.STRANG_STACK, 1))
    return path


AMR_STRANG_CYCLES = (738, 30)

# restart header after "<par_end>\n": nmb_total, root_level (int), RegionSize (9 Real),
# mesh_indcs, mb_indcs (RegionIndcs: 19 int each), then time, dt, ...
_HDR_SIZE = (10, 4 + 4, 9 * 8, 2 * 19 * 4)


def build(kind):
    """Configure + build the maglif pgen; return its run dir.  kind: cpu|mpi|gpu."""
    if kind == "mpi":
        build_dir = testutils.pgen_build_dir("maglif_mpi")
        flags = ["-D", "Athena_ENABLE_MPI=ON"]
    else:
        build_dir = testutils.pgen_build_dir("maglif")
        flags = []
        if kind == "gpu":
            arch = os.environ.get("ATHENAK_GPU_ARCH", "Kokkos_ARCH_AMPERE80")
            nvcc = os.environ.get("ATHENAK_NVCC_WRAPPER",
                                  os.path.join(REPO, "kokkos", "bin", "nvcc_wrapper"))
            flags = ["-D", "Kokkos_ENABLE_CUDA=On", "-D", f"{arch}=On",
                     "-D", f"CMAKE_CXX_COMPILER={nvcc}"]
        # the maglif _cpu and _gpu tests share build_pgen/maglif; Kokkos keeps its
        # backend across a reconfigure, so start clean when the backend must change
        cache = os.path.join(build_dir, "CMakeCache.txt")
        if os.path.isfile(cache):
            with open(cache) as f:
                is_cuda = "KOKKOS_ENABLE_CUDA:BOOL=ON" in f.read().upper()
            if is_cuda != (kind == "gpu"):
                shutil.rmtree(build_dir, ignore_errors=True)
    original = os.getcwd()
    try:
        os.chdir(REPO)
        config = ["cmake"] + flags + ["-D", "PROBLEM=maglif", "-B", build_dir]
        if not testutils.run_command(config):
            raise RuntimeError("CMake configuration of the maglif pgen failed")
        os.chdir(os.path.join(build_dir, "src"))
        if not testutils.run_command(["make", "-j", f"{os.cpu_count()}"]):
            raise RuntimeError("build of the maglif pgen failed")
    finally:
        os.chdir(original)
    return os.path.join(build_dir, "src")


def _deck(src, rundir, tag, dump_cycle, per_rank):
    """Copy of ``src`` with a restart output every ``dump_cycle`` cycles."""
    path = os.path.join(rundir, f"rst447_{tag}.athinput")
    with open(src) as f:
        text = f.read()
    extra = "single_file_per_rank = true\n" if per_rank else ""
    with open(path, "w") as f:
        f.write(text + f"\n<output9>\nfile_type = rst\ndcycle = {dump_cycle}\n{extra}")
    return path


def _rst_path(rundir, base, index, rank=None):
    sub = "" if rank is None else f"rank_{rank:08d}"
    return os.path.join(rundir, "rst", sub, f"{base}.{index:05d}.rst")


def _run(rundir, cmd, log):
    original = os.getcwd()
    try:
        os.chdir(rundir)
        with open(log, "w") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        with open(log) as f:
            out = f.read()
        return proc.returncode == 0, out
    finally:
        os.chdir(original)


def _rst_payload(path):
    """Restart file from the time field on (plus RegionSize), see _HDR_SIZE."""
    with open(path, "rb") as f:
        raw = f.read()
    p = raw.index(b"<par_end>")
    a = p + _HDR_SIZE[0] + _HDR_SIZE[1]
    b = a + _HDR_SIZE[2]
    return raw[a:b] + raw[b + _HDR_SIZE[3]:]


def _cycle_lines(out, after):
    """{cycle: 'time=... dt=...'} for the diagnostic lines with cycle > after."""
    lines = {}
    for m in re.finditer(r"cycle=(\d+) (time=\S+ dt=\S+)", out):
        c = int(m.group(1))
        if c > after:
            lines[c] = m.group(2)
    return lines


def _hst_rows(path):
    """{time string: row string} of a history file (data rows only)."""
    rows = {}
    if not os.path.isfile(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows[line.split()[0]] = line.strip()
    return rows


def round_trip(rundir, launcher, src_deck, tag, args, cycles, per_rank=0,
               launcher_rest=None):
    """Full run to N+K with a dump at N, restart from N to N+K; assert bitwise equal.

    launcher: the command prefix ([] or ["mpirun", "-np", "4"]).  per_rank: number of
    ranks writing one restart file each (single_file_per_rank), 0 for a shared file.
    launcher_rest: the prefix of the restarted run when it differs (#449: a restart on
    another number of ranks); the history rows are then not compared (their sums over
    ranks are added in another order), the cycle lines and the final state are.
    Returns a dict of the numbers a caller may check further (n_rows: history rows
    compared).
    """
    if launcher_rest is None:
        launcher_rest = launcher
    n, k = cycles
    deck = _deck(src_deck, rundir, tag, n, per_rank > 0)
    ranks = list(range(per_rank)) if per_rank else [None]
    common = args + ["time/ndiag=1", f"time/nlim={n + k}", "time/tlim=1.0e6"]
    full, rest = f"rst447_{tag}_full", f"rst447_{tag}_rest"
    for base in (full, rest):
        for name in (f"{base}.user.hst", f"{base}.mhd.hst"):
            if os.path.exists(os.path.join(rundir, name)):
                os.remove(os.path.join(rundir, name))
    ok, out_full = _run(rundir, launcher + ["./athena", "-i", deck] + common
                        + [f"job/basename={full}"], f"{full}.log")
    assert ok, f"[{tag}] uninterrupted run failed:\n{out_full[-3000:]}"
    dump = os.path.relpath(_rst_path(rundir, full, 1, ranks[0]), rundir)
    assert os.path.isfile(os.path.join(rundir, dump)), f"[{tag}] no dump at cycle {n}"
    ok, out_rest = _run(rundir, launcher_rest + ["./athena", "-r", dump] + common
                        + [f"job/basename={rest}"], f"{rest}.log")
    assert ok, f"[{tag}] restarted run failed:\n{out_rest[-3000:]}"

    # time step and time of every step after the restart
    lf, lr = _cycle_lines(out_full, n), _cycle_lines(out_rest, n)
    assert len(lf) >= k, f"[{tag}] uninterrupted run made {len(lf)} steps after {n}"
    for c in sorted(lf):
        assert lr.get(c) == lf[c], (
            f"[{tag}] cycle {c} after the restart: {lr.get(c)} != {lf[c]} "
            f"(uninterrupted)")
    # every cell of the final state (ghosts included), time, dt, cycle, records
    for rank in ranks:
        fin_full = _rst_path(rundir, full, 2, rank)
        fin_rest = _rst_path(rundir, rest, 2, rank)
        assert _rst_payload(fin_rest) == _rst_payload(fin_full), (
            f"[{tag}] final state after the restart (file of rank {rank}) differs from "
            f"the uninterrupted run")
    # history rows after the restart (both runs write the same output times)
    rf = _hst_rows(os.path.join(rundir, f"{full}.user.hst"))
    rr = _hst_rows(os.path.join(rundir, f"{rest}.user.hst"))
    if launcher_rest != launcher:
        return {"n_rows": 0, "out_full": out_full, "out_rest": out_rest}
    for t, row in rr.items():
        assert rf.get(t) == row, f"[{tag}] history row at t={t}: {row} != {rf.get(t)}"
    return {"n_rows": len(rr), "out_full": out_full, "out_rest": out_rest}


def post_dump_regrid(rundir, launcher, tag, n):
    """(created, deleted): the MeshBlocks the AMR check right after the dump of a
    round_trip leg (re)fines and derefines.  Restarts from the dump at cycle n and stops
    at once (time/nlim=n): Driver::Initialize still runs that check (#447), and Finalize
    prints the totals."""
    full = f"rst447_{tag}_full"
    dump = os.path.relpath(_rst_path(rundir, full, 1, None), rundir)
    base = f"rst447_{tag}_pd"
    ok, out = _run(rundir, launcher + ["./athena", "-r", dump, f"time/nlim={n}",
                                       f"job/basename={base}"], f"{base}.log")
    assert ok, f"[{tag}] post-dump check run failed:\n{out[-3000:]}"
    m = re.search(r"(\d+) MeshBlocks created, (\d+) deleted by AMR", out)
    assert m, f"[{tag}] no AMR summary in the post-dump check run"
    return int(m.group(1)), int(m.group(2))


def final_dump_round_trip(rundir, launcher, src_deck, tag, args, cycles):
    """Restart from the file Finalize writes when a run stops at nlim = N (after that
    step's AMR check and NewTimeStep: it holds the NEXT dt), run to N+K, and compare
    with the uninterrupted run to N+K (final restart data byte-identical)."""
    n, k = cycles
    deck = _deck(src_deck, rundir, tag, 10**7, False)
    common = args + ["time/ndiag=1", "time/tlim=1.0e6"]
    full, part, rest = (f"rst447_{tag}_{x}" for x in ("full", "part", "rest"))
    ok, out = _run(rundir, launcher + ["./athena", "-i", deck, f"time/nlim={n + k}"]
                   + common + [f"job/basename={full}"], f"{full}.log")
    assert ok, f"[{tag}] uninterrupted run failed:\n{out[-3000:]}"
    ok, out = _run(rundir, launcher + ["./athena", "-i", deck, f"time/nlim={n}"]
                   + common + [f"job/basename={part}"], f"{part}.log")
    assert ok, f"[{tag}] run to cycle {n} failed:\n{out[-3000:]}"
    dump = os.path.relpath(_rst_path(rundir, part, 1), rundir)
    ok, out = _run(rundir, launcher + ["./athena", "-r", dump, f"time/nlim={n + k}"]
                   + common + [f"job/basename={rest}"], f"{rest}.log")
    assert ok, f"[{tag}] restart from the final dump failed:\n{out[-3000:]}"
    assert _rst_payload(_rst_path(rundir, rest, 2)) == \
        _rst_payload(_rst_path(rundir, full, 1)), (
            f"[{tag}] restart from the final dump of cycle {n} differs from the "
            f"uninterrupted run at cycle {n + k}")


# Restart files written by main 8714165b (before #447), the format without the problem-
# generator and step records: the circuit deck (meshblock/nx1=32, nlim=40) in modes
# driven and coupled_circuit, and the (r,z) AMR deck on a 16 x 8 root grid of 4 x 4
# MeshBlocks (12 blocks refined by cycle 40).  Each is the cycle-40 file, gzipped.
LEGACY_DIR = os.path.join(REPO, "tst", "inputs", "rst447_legacy")
LEGACY_PGEN_WARNING = "the restart file has no maglif state record"
LEGACY_PGEN_FATAL = "is not known"
LEGACY_AMR_WARNING = "restart file has no AMR cycle counters"
LEGACY_W0_WARNING = "restart file has no primitive internal energy w0"


def legacy_restart(rundir, launcher, name, extra_cycles=20):
    """Restart from a file written before #447; return (ok, log text)."""
    src = os.path.join(LEGACY_DIR, f"{name}.00001.rst.gz")
    dst = os.path.join(rundir, f"rst447_legacy_{name}.rst")
    with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(fi.read())
    return _run(rundir, launcher + ["./athena", "-r", os.path.basename(dst),
                                    f"time/nlim={40 + extra_cycles}", "time/ndiag=1",
                                    f"job/basename=rst447_legacy_{name}"],
                f"rst447_legacy_{name}.log")


def mode_change_refused(rundir, launcher, tag):
    """A restart that changes problem/current_mode must stop with a FATAL (#447)."""
    dump = os.path.join("rst", f"rst447_{tag}_full.00001.rst")
    ok, out = _run(rundir, launcher + ["./athena", "-r", dump,
                                       "problem/current_mode=voltage_rlc",
                                       "time/nlim=1", "job/basename=rst447_bad"],
                   "rst447_bad.log")
    return (not ok) and ("cannot change the drive mode" in out), out
