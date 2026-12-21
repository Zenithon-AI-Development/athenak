"""
Shared helpers for the AMR derefinement conservation tests (#451).

A derefined parent MeshBlock is the volume-weighted restriction of its children, so its
total of every conserved variable equals the sum over the children (Berger & Colella
1989, J. Comput. Phys. 82, 64: conservative coarsening).  The same holds for the B_phi
flux through the (r,z) half-plane, sum B_phi dr dz over the b0.x2f faces (RestrictFC
averages the 4 equal-area child faces).  The check reads the
state on both sides of one AMR check of the step loop, from restart files:

  * the dump written inside the step loop at cycle C holds u0 BEFORE the AMR check of
    that cycle (the outputs come first, Driver::Execute);
  * the file Finalize writes when the run stops at nlim = C holds u0 AFTER it.

For every MeshBlock of the second file that is new and whose children are in the first,
sum_cells u V over the parent is compared with the sum over the children, with the cell
volume V = (r_+^2 - r_-^2)/2 dz of the (r,z) mode (the 2 pi cancels; RestrictCC uses the
same weights, ADR-0016).  Exact arithmetic gives equality; in floating point the two sums
of n terms each differ by at most gamma_n sum|x| (Higham 2002, Accuracy and Stability of
Numerical Algorithms, 2nd ed., eq. 4.4; gamma_n = n u/(1 - n u), u = 2^-53), plus the
rounding of the restriction itself (a few u per parent cell).  The gate is
(n_children + n_parent + 8) u sum|children|, where n counts the cells summed.

The derefinement cycles are found from the run itself (a history row every cycle holds
the MeshBlock count before that cycle's AMR check), not hard-coded.

Used by test_verify_amr_deref_conservation_{cpu,mpicpu,gpu}.py.  Helper (not a
``test_*`` module, so pytest does not collect it directly).
"""

import os
import struct
import subprocess

import numpy as np

import test_suite.testutils as testutils

REPO = testutils._repo_root()
AMR_DECK = os.path.join(REPO, "tst", "inputs", "maglif_rz_amr.athinput")

# The Strang-split matter-radiation stack of tst/inputs/maglif_smoke.athinput, added to
# the (r,z) AMR liner deck: its after-side second halves change the gas energy u0(IEN)
# after the last RestrictU of the step (the #451 defect).  Mass is not changed by them.
STRANG_STACK = """
strang_split          = true
fld_operator_split    = true
fld_c_light           = 10.0
fld_chi               = 1000.0
fld_n_larsen          = 2.0
fld_e_source          = -1.0
mrad_coupling         = true
mrad_chi_a            = 0.04
mrad_cv               = 1.5e-3
mrad_arad             = 1.0e-6
mrad_clight           = 10.0
"""

# The Strang-split resistive B_phi diffusion coupled to the live field (resb_couple_b0):
# its second half writes B_phi back into b0.x2f after the last RestrictB of the step.
RESB_STACK = """
strang_split          = true
resb_operator_split   = true
resb_eta              = 1.0e-3
resb_couple_b0        = true
"""
STACKS = {"plain": "", "strang": STRANG_STACK, "resb": RESB_STACK}

# geometry of maglif_rz_amr.athinput (checked against the deck text in make_deck)
NX1, NX3, X1MAX, X3MAX = 64, 32, 1.0, 0.5
MBX1, MBX3, NG, NMHD = 8, 8, 2, 5
U_ROUND = 2.0**-53


def make_deck(rundir, tag, stack):
    """Copy of the AMR deck with an operator stack (STACKS) + a restart output."""
    with open(AMR_DECK) as f:
        text = f.read()
    for key in ("nx1       = 64", "nx3       = 32", "x1min     = 0.0",
                "x1max     = 1.0", "x3min     = 0.0", "x3max     = 0.5",
                "nx1       = 8", "nx3       = 8", "nghost    = 2"):
        assert key in text, f"maglif_rz_amr.athinput changed: '{key}' not found"
    anchor = "pfloor      = 1.0e-6"
    assert anchor in text
    text = text.replace(anchor, anchor + "\n" + STACKS[stack], 1)
    path = os.path.join(rundir, f"deref451_{tag}.athinput")
    with open(path, "w") as f:
        f.write(text + "\n<output9>\nfile_type = rst\ndcycle = 100000000\n"
                "single_file_per_rank = false\n")
    return path


def _run(rundir, cmd, log):
    with open(os.path.join(rundir, log), "w") as f:
        proc = subprocess.run(cmd, cwd=rundir, stdout=f, stderr=subprocess.STDOUT)
    with open(os.path.join(rundir, log)) as f:
        out = f.read()
    assert proc.returncode == 0, f"{' '.join(cmd)} failed:\n{out[-3000:]}"
    return out


def derefinement_cycles(rundir, launcher, deck, tag, nlim):
    """Cycles whose AMR check removed MeshBlocks (from a history row every cycle)."""
    base = f"deref451_{tag}_h"
    hst = os.path.join(rundir, f"{base}.user.hst")
    if os.path.exists(hst):
        os.remove(hst)
    _run(rundir, launcher + ["./athena", "-i", deck, f"time/nlim={nlim}",
                             "time/ndiag=100000", "output1/dt=1.0e-12",
                             f"job/basename={base}"], f"{base}.log")
    with open(hst) as f:
        header = [ln for ln in f if ln.startswith("#")][-1]
    col = [c.split("=")[1] for c in header.split()[1:] if "=" in c].index("nmb")
    nmb = np.loadtxt(hst)[:, col]
    # row k is written at the end of cycle k (row 0: the initial output), before the
    # AMR check of that cycle; a drop from row k to row k+1 is the check of cycle k
    return [k for k in range(len(nmb) - 1) if nmb[k + 1] < nmb[k]]


def _load(paths):
    """{(lx1, lx3, level): (totals, sum|.|, ncells, rank)} over the active cells.

    paths: the shared restart file, or the per-rank files (single_file_per_rank) in rank
    order: rank r holds the next contiguous range of MeshBlock ids (gid order), and its
    file ends with the data of exactly those MeshBlocks."""
    locs, root, blocks = None, None, []
    for rank, path in enumerate(paths):
        with open(path, "rb") as f:
            raw = f.read()
        p = raw.index(b"<par_end>") + len(b"<par_end>\n")
        nmb, root = struct.unpack_from("ii", raw, p)
        q = p + 8 + 9*8 + 2*19*4 + 2*8 + 4   # RegionSize, 2 RegionIndcs, time, dt, ncycle
        locs = [struct.unpack_from("iiii", raw, q + 16*m) for m in range(nmb)]
        # data: the per-MeshBlock size (u0, b0, then the cell arrays appended after them:
        # erad, ...) is stored just before the MeshBlock data, which end the file
        hdr_end = q + 16*nmb
        n1, n3 = MBX1 + 2*NG, MBX3 + 2*NG
        base = 8*(NMHD*n3*n1 + (n1 + 1)*n3 + 2*n3*n1 + (n3 + 1)*n1)
        found = None
        for extra in range(16):
            ds = base + 8*extra*n3*n1
            for nb in range(1, nmb + 1):
                start = len(raw) - nb*ds
                if start - 8 < hdr_end:
                    break
                if struct.unpack_from("<Q", raw, start - 8)[0] == ds:
                    found = (ds, nb, start)
                    break
            if found:
                break
        assert found, f"{path}: MeshBlock data size not found"
        ds, nb, start = found
        if len(paths) == 1:
            assert nb == nmb, f"{path}: {nb} MeshBlocks of data for {nmb}"
        blocks += [(raw, start + b*ds, rank) for b in range(nb)]
    assert len(blocks) == len(locs), "per-rank files do not hold every MeshBlock"
    n1, n3 = MBX1 + 2*NG, MBX3 + 2*NG
    ucnt = NMHD*n3*n1
    out = {}
    for (lx1, _lx2, lx3, lev), (raw, off, rank) in zip(locs, blocks):
        u = np.frombuffer(raw, "<f8", ucnt, off).reshape(NMHD, n3, n1)
        u = u[:, NG:NG + MBX3, NG:NG + MBX1]
        # b0.x2f (B_phi faces; (k, j, i) with 2 j-faces in the (r,z) mode), after x1f
        o2 = off + 8*(ucnt + (n1 + 1)*n3)
        bphi = np.frombuffer(raw, "<f8", 2*n3*n1, o2).reshape(n3, 2, n1)
        bphi = bphi[NG:NG + MBX3, 0, NG:NG + MBX1]
        fac = 2**(lev - root)
        dr, dz = X1MAX/(NX1*fac), X3MAX/(NX3*fac)
        r = (lx1*MBX1 + np.arange(MBX1 + 1))*dr
        vol = (0.5*(r[1:]**2 - r[:-1]**2)*dz)[None, None, :]
        # conserved totals: sum u V per variable, and the B_phi flux through the (r,z)
        # half-plane, sum B_phi dr dz (RestrictFC averages the 4 equal-area faces)
        tot = np.append((u*vol).sum(axis=(1, 2)), bphi.sum()*dr*dz)
        tab = np.append((np.abs(u)*vol).sum(axis=(1, 2)), np.abs(bphi).sum()*dr*dz)
        out[(lx1, lx3, lev)] = (tot, tab, MBX1*MBX3, rank)
    return out


def check_derefinement(rundir, launcher, deck, tag, cycle, nranks_files=0):
    """Run to `cycle` with a dump there.  Returns (n parents, worst rel err per variable,
    gate, n parents with a child on another rank); rel err = |parent - sum(children)| /
    sum|children|.  nranks_files > 0: one restart file per rank (single_file_per_rank),
    which shows on which rank each MeshBlock lives before and after the regrid."""
    base = f"deref451_{tag}_c{cycle}"
    if nranks_files:
        files = [[os.path.join(rundir, "rst", f"rank_{r:08d}", f"{base}.{n:05d}.rst")
                  for r in range(nranks_files)] for n in (1, 2)]
    else:
        files = [[os.path.join(rundir, "rst", f"{base}.{n:05d}.rst")] for n in (1, 2)]
    for path in files[0] + files[1]:
        if os.path.exists(path):
            os.remove(path)
    extra = ["output9/single_file_per_rank=true"] if nranks_files else []
    _run(rundir, launcher + ["./athena", "-i", deck, f"time/nlim={cycle}",
                             "time/ndiag=100000", "output1/dt=1.0",
                             f"output9/dcycle={cycle}", f"job/basename={base}"] + extra,
         f"{base}.log")
    pre, post = _load(files[0]), _load(files[1])
    worst = np.zeros(NMHD + 1)
    gate = np.inf
    npar = ncross = 0
    for (lx1, lx3, lev), (tot, _ab, ncp, prank) in post.items():
        if (lx1, lx3, lev) in pre:
            continue
        kids = [(2*lx1 + i, 2*lx3 + k, lev + 1) for i in (0, 1) for k in (0, 1)]
        if not all(c in pre for c in kids):
            continue
        npar += 1
        if any(pre[c][3] != prank for c in kids):
            ncross += 1
        ksum = sum(pre[c][0] for c in kids)
        kabs = sum(pre[c][1] for c in kids)
        nk = sum(pre[c][2] for c in kids)
        worst = np.maximum(worst, np.abs(tot - ksum)/np.maximum(kabs, 1e-300))
        gate = min(gate, (nk + ncp + 8)*U_ROUND)
    return npar, worst, gate, ncross


def assert_conservative(rundir, launcher, tag, stack, nlim, nderef, nranks_files=0):
    """The first `nderef` derefinements of the deck conserve every variable.  Returns the
    number of derefined parents that had a child on another rank (nranks_files > 0)."""
    deck = make_deck(rundir, tag, stack)
    cycles = derefinement_cycles(rundir, launcher, deck, tag, nlim)
    assert len(cycles) >= nderef, (
        f"[{tag}] only {len(cycles)} derefinement(s) by cycle {nlim}: {cycles}")
    ncross_all = 0
    names = ("mass", "r-momentum", "phi-momentum", "z-momentum", "total energy",
             "B_phi flux")
    for c in cycles[:nderef]:
        npar, worst, gate, ncross = check_derefinement(rundir, launcher, deck, tag, c,
                                                       nranks_files)
        ncross_all += ncross
        assert npar > 0, f"[{tag}] cycle {c}: no derefined parent found in the dumps"
        print(f"[{tag}] cycle {c}: {npar} parents ({ncross} across ranks), rel err "
              "(d, m1, m2, m3, E, Phi) = " + " ".join(f"{w:.2e}" for w in worst)
              + f", gate {gate:.2e}")
        for n, w in enumerate(worst):
            assert w <= gate, (
                f"[{tag}] derefinement at cycle {c}: {names[n]} of the parent differs "
                f"from the sum over its children by {w:.3e} (relative to sum|children|),"
                f" above the round-off bound {gate:.2e}: the parent was not built from "
                f"the children's current state")
    return ncross_all
