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
References: closed form (steady uniform-current Z-pinch field; current-free
1/r field).
"""

# Modules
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
