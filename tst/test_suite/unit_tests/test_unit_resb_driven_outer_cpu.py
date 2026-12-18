"""
Coupled resb outer-ghost unit test (#276).

Builds src/pgen/unit_tests/resb_driven_outer_test.cpp (-D
PROBLEM=unit_tests/resb_driven_outer_test) and runs it.  In the coupled resb path
(resb_couple_b0) the resistive B_phi operator must take its outer-x1 ghost from the live
b0's driven boundary, not the B_phi = 0 node (-B_phi(ie)) of the uncoupled verification
mode, which drained a circuit-held field out of the outer face every step.

Oracle: Layer 1 -- analytic.  With uniform eta, B_phi = C r (uniform J_z) is an exact
steady state of the continuous AND the discrete cylindrical resistive operator (the
conservative radial divergence of the constant face gradient cancels -eta B/r^2 to
round-off).  With b0's outer ghosts at the driven value C r_g, the real coupled step
(CoupleResbBphiFromB0 -> RKL2 super-step at 50x the explicit dt -> CoupleResbBphiToB0)
must leave b0.x2f = C r to 1e-10; the old B_phi = 0 ghost removes O(1) of the outer
field.  Radial ghosts of b0 are seeded with junk so internal block faces must come
from the neighbour exchange.  A second leg uses the variable-eta curl form (#207): a
current core (eta = 0) inside a vacuum field B = C a^2/r whose eta is large and steps by
1e3; every face E_z is 0, so the field must stay fixed to 1e-10 (the issue's acceptance
test; the old ghost drains 0.22 of the outer field).  Also checks the nocurrent
(vacuum) mode ghost B(ie) r_ie/r_g, and that resb_deposit_heat with a driven (user)
outer face is refused unless the #280 face split (local eta J^2) is on.
#295 item 3: the same legs on an annulus (x1min = 0.25, user inner face filled with the
profile): the coupled operator must take b0's inner ghost; the old antisymmetric (axis)
ghost pins B_phi = 0 at r_min and drains the inner cells.
#371: SMR legs (resb_driven_outer_smr_test.athinput, a 2D (r,z) mesh with the z band
[0.25, 0.75] refined over the whole radius).  The coarse/fine faces in z end on the
driven radial faces, so the prolongation of the fine ghost rows there reads the coarse
ghost across the driven face.  B = C r stays an exact steady state of the refined
discrete problem only if that coarse ghost holds the driven value (C r at the coarse
ghost centre); the stale (zero) coarse ghost of the old code flattens the prolongation
slope and drains the outer cells by 1.3e-3 C R.  The pgen also reads the coarse ghosts
back directly: C r_g at the driven faces, -B(cis) at the axis, zero-gradient at physical
z faces.
References: closed form (steady uniform-current Z-pinch field; current-free
1/r field); Athena++ physical BCs on the coarse buffer before prolongation (Stone et
al. 2020, ApJS 249, 4).
"""

# Modules
import os
import subprocess

import test_suite.testutils as testutils


def test_single_block():
    """One MeshBlock: the outer ghost is the driven value."""
    passed = testutils.run_unit_test("resb_driven_outer_test")
    assert passed, "resb_driven_outer_test (single block) reported a failing check"


def test_radial_blocks():
    """Four radial MeshBlocks: internal faces keep the neighbour exchange."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test", args=["meshblock/nx1=16"]
    )
    assert passed, "resb_driven_outer_test (4 radial blocks) reported a failing check"


def test_deposit_heat_refused():
    """#276 review: deposit + driven outer face would bill circuit energy to electrons."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test", args=["mhd/resb_deposit_heat=true"]
    )
    assert not passed, "resb_deposit_heat with a driven outer face must be refused"


def test_deposit_face_split_allowed():
    """With the #280 local face Ohmic heat the deposit is allowed, and the coupled step
    (MHD::ResbSuperstep with the face split) still holds the driven field."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test",
        args=["mhd/resb_deposit_heat=true", "mhd/resb_heat_face_split=true"],
    )
    assert passed, "deposit + face split with a driven outer face reported a failure"


ANNULUS = ["mesh/x1min=0.25", "mesh/nx1=48", "mesh/ix1_bc=user"]


def test_annulus():
    """#295 item 3: on an annulus (x1min > 0, user inner face) the coupled operator takes
    its inner ghost from b0 too; the antisymmetric (axis) ghost would drain r_min."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test", args=ANNULUS + ["meshblock/nx1=48"]
    )
    assert passed, "resb_driven_outer_test (annulus) reported a failing check"


def test_annulus_radial_blocks():
    """#295 item 3 on four radial MeshBlocks."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test", args=ANNULUS + ["meshblock/nx1=12"]
    )
    assert passed, "resb_driven_outer_test (annulus, 4 blocks) failed a check"


def test_annulus_deposit_refused():
    """#295: the per-cell deposit is refused for a driven inner face on an annulus too.
    The outer face is made non-driven so only the inner face can trigger it, and the
    FATAL text is checked (a failing physics check would also give a nonzero exit)."""
    assert testutils.run_unit_test(
        "resb_driven_outer_test", args=ANNULUS + ["meshblock/nx1=48"]
    ), "annulus leg (build) failed"
    exe = os.path.join(testutils.unit_build_dir("resb_driven_outer_test"), "src",
                       "athena")
    deck = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        "resb_driven_outer_test.athinput")
    out = subprocess.run(
        [exe, "-i", deck] + ANNULUS
        + ["meshblock/nx1=48", "mesh/ox1_bc=outflow", "mhd/resb_deposit_heat=true"],
        capture_output=True, text=True, errors="replace", check=False,
    )
    assert out.returncode != 0, "deposit with a driven annulus inner face must fail"
    assert "(annulus inner-x1 face)" in out.stdout, \
        f"expected the annulus inner-x1 FATAL:\n{out.stdout[-1500:]}"


def test_annulus_deposit_face_split_allowed():
    """#295: with the #280 face split the deposit is allowed on the annulus."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test",
        args=ANNULUS + ["meshblock/nx1=48", "mhd/resb_deposit_heat=true",
                        "mhd/resb_heat_face_split=true"],
    )
    assert passed, "annulus deposit + face split reported a failure"


SMR_DECK = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        "resb_driven_outer_smr_test.athinput")
SMR_ANNULUS = ["mesh/x1min=0.25", "mesh/ix1_bc=user", "refined_region1/x1min=0.25"]


def test_smr_axis():
    """#371: refined z band ending on the driven outer face (axis inner face)."""
    passed = testutils.run_unit_test("resb_driven_outer_test", input_file=SMR_DECK)
    assert passed, "resb_driven_outer_test (SMR, axis) reported a failing check"


def test_smr_outflow_z():
    """#371: the same with physical (outflow) z faces: zero-gradient coarse z ghosts."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test", input_file=SMR_DECK,
        args=["mesh/ix3_bc=outflow", "mesh/ox3_bc=outflow"],
    )
    assert passed, "resb_driven_outer_test (SMR, outflow z) reported a failing check"


def test_smr_annulus():
    """#371: refined z band ending on both driven radial faces of an annulus."""
    passed = testutils.run_unit_test(
        "resb_driven_outer_test", input_file=SMR_DECK, args=SMR_ANNULUS,
    )
    assert passed, "resb_driven_outer_test (SMR, annulus) reported a failing check"
