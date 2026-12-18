"""
Options that write the total energy are refused without an energy equation (#414).

With ``eos = isothermal`` the MHD (Hydro) state has 4 conserved variables, so the index
IEN = 4 is the first passive scalar, or past the end of u0 when nscalars = 0.  These
options write (or read) u0(IEN) and had no EOS check, so an isothermal run went on with a
corrupted scalar or an out-of-range write (each leg below ran one cycle with exit 0
before #414):

  - <mhd> resb_couple_b0 (with resb_operator_split): CoupleResbBphiToB0 bills the B_phi
    field-energy change to IEN;
  - <mhd> mrad_coupling (with fld_operator_split, strang_split): the gas side of the
    matter-radiation exchange;
  - <mhd> acond_operator_split: anisotropic conduction diffuses IEN on T from IEN;
  - <mhd_srcterms> / <hydro_srcterms> ism_cooling and rel_cooling: subtract the
    cooling from IEN;
  - <mesh_refinement> prolong_primitives (the linear-wave decks are AMR): the coarse/
    fine conversion in prolong_prims.cpp uses the ideal-gas closure on IEN.
The maglif pgen likewise refuses an EOS that is neither ideal nor tabulated (its
initial state, ox1 diode boundary and user history use IEN; no leg, it needs the
maglif build).

The run must now stop at start-up with a FATAL that names the option. Legs (suite
binary, linear-wave decks (2-level AMR), one cycle): each option with eos = isothermal
-> FATAL with the #414 message and the option's name; control: the same deck with eos =
ideal runs and every printed dt is positive and finite, so the stop comes from the guard
and not from another requirement of the option. Every leg checks the message, so a run
that stops for another reason does not pass. The other split paths that touch the energy
(eiq_coupling, ele_pdv, mgfld_coupling, <burn>, <preheat>) already require an EOS that
evolves the energy, explicit conduction is refused by #380, and the explicit Ohmic and
viscous energy fluxes are skipped for a non-ideal EOS.

Oracle: n/a -- infrastructure.  A start-up guard (exit status and message), not a
physical result.
"""

import math
import re
import subprocess

import pytest

GUARD = "has no energy equation (no total energy u0(IEN))"
STEP1 = ["time/nlim=1", "time/tlim=1.0e3", "job/basename=energy_eos_guard"]
SMALL = ["mesh/nx1=16", "mesh/nx2=8", "mesh/nx3=8"]

# option name in the message -> blocks/parameters added to the deck
MHD_CASES = {
    "resb_couple_b0": {"mhd": {"resb_operator_split": "true",
                               "resb_couple_b0": "true"}},
    "mrad_coupling": {"mhd": {"fld_operator_split": "true", "strang_split": "true",
                              "mrad_coupling": "true"}},
    "acond_operator_split": {"mhd": {"acond_operator_split": "true"}},
    "ism_cooling": {"mhd_srcterms": {"ism_cooling": "true", "hrate": "0.0"},
                    "units": {"length_cgs": "1.0"}},
    "rel_cooling": {"mhd_srcterms": {"rel_cooling": "true", "crate_rel": "0.0"}},
    "prolong_primitives": {"mesh_refinement": {"prolong_primitives": "true"}},
}
HYDRO_CASES = {
    "ism_cooling": {"hydro_srcterms": {"ism_cooling": "true", "hrate": "0.0"},
                    "units": {"length_cgs": "1.0"}},
    "rel_cooling": {"hydro_srcterms": {"rel_cooling": "true", "crate_rel": "0.0"}},
    "prolong_primitives": {"mesh_refinement": {"prolong_primitives": "true"}},
}


def _deck(src, fluid, eos, blocks, tag):
    """Copy deck ``src`` with ``<fluid> eos`` set and ``blocks`` (block -> params) added
    (AthenaK refuses command-line parameters a deck does not have)."""
    with open(src) as fh:
        txt = fh.read()
    txt, n = re.subn(rf"(<{fluid}>\s*\neos\s*=\s*)\w+", rf"\g<1>{eos}", txt, count=1)
    assert n == 1, f"<{fluid}> eos line not found in {src}"
    for blk, prm in blocks.items():
        add = "".join(f"{k} = {v}\n" for k, v in prm.items())
        if f"<{blk}>\n" in txt:
            txt = txt.replace(f"<{blk}>\n", f"<{blk}>\n{add}", 1)
        else:
            txt += f"\n<{blk}>\n{add}"
    path = f"energy_eos_guard_{fluid}_{tag}_{eos}.athinput"
    with open(path, "w") as fh:
        fh.write(txt)
    return path


def _athena(deck):
    proc = subprocess.run(["./athena", "-i", deck] + STEP1 + SMALL,
                          capture_output=True, text=True, errors="replace")
    return proc.returncode, proc.stdout + proc.stderr


def _pair(src, fluid, name, blocks):
    rc, out = _athena(_deck(src, fluid, "isothermal", blocks, name))
    assert rc != 0, f"{fluid} {name}: isothermal run did not stop (#414)"
    assert GUARD in out and name in out, (
        f"{fluid} {name}: stopped (rc={rc}) without the #414 message naming the "
        f"option; output tail:\n{out[-2000:]}")
    rc, out = _athena(_deck(src, fluid, "ideal", blocks, name))
    assert rc == 0, f"{fluid} {name}: ideal control failed (rc={rc}):\n{out[-2000:]}"
    dts = [float(x) for x in re.findall(r"dt=\s*([-+0-9.eE]+)", out)]
    assert dts, f"{fluid} {name}: no dt in the control output:\n{out[-2000:]}"
    for dt in dts:
        assert dt > 0.0 and math.isfinite(dt), f"{fluid} {name}: bad dt {dt}"


@pytest.mark.parametrize("name", sorted(MHD_CASES))
def test_mhd_isothermal_energy_option_refused(name):
    _pair("inputs/lwave_mhd.athinput", "mhd", name, MHD_CASES[name])


@pytest.mark.parametrize("name", sorted(HYDRO_CASES))
def test_hydro_isothermal_cooling_refused(name):
    _pair("inputs/lwave_hydro.athinput", "hydro", name, HYDRO_CASES[name])
