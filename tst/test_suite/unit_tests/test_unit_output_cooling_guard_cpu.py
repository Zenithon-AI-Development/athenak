"""
Derived outputs and optically thin cooling refuse states they are not defined for (#435).

Before #435 each red leg below either crashed or ran on with a wrong or out-of-range
read:

  - <mhd_srcterms> / <hydro_srcterms> ism_cooling without a <units> block: the cooling
    converts T, rho and Lambda to CGS through pmy_pack->punit, a null pointer without
    <units> (segfault, rc -11, on the first step);
  - <mhd_srcterms> ism_cooling / rel_cooling with eos = tabulated_3t: the cooling took
    T = (gamma-1) e/rho, the ideal-gas law, which is not the tabulated material's
    temperature (T_e, T_i come from the table), and left the electron energy untouched;
  - <output> variable = mhd_sgs with eos = isothermal: the SGS moments read u0(IEN),
    past the end of u0 (nmhd = 4, nscalars = 0);
  - <output> variable = hydro_sgs: its index lies in the MHD range of the physics check,
    so a Hydro-only run was refused ("no MHD object") and an MHD-only run dereferenced
    the null phydro; with eos = isothermal it read past u0 like mhd_sgs;
  - <output> pdf with variable_2 = temperature: variable_2 was not validated; the
    unregistered 'temperature' branch of ComputeDerivedVariable overwrote the derived
    slot of variable (from w0(IEN,i+1)/w0(IDN,i-1)) and loaded no pdf field, so the
    2-D pdf read past the loaded fields (rc -11).  The branch is removed and variable_2
    goes through the same checks as variable;
  - <output> pdf with a field group as variable_2 (mhd_bcc, three fields): the 2-D pdf
    binned bcc1 as variable_2 and ignored the rest; each pdf variable must now load
    exactly one field.

Each refused leg must stop at start-up with a FATAL naming the option (message checked,
so a stop for another reason does not pass).  Controls (the same deck and option in a
state where the quantity is defined) must run one cycle with exit 0 and a positive,
finite dt; the hydro_sgs Hydro-only control was itself refused before #435.

Oracle: n/a -- infrastructure.  Start-up guards (exit status and message), not a
physical result.  Legs use the suite binary on the 2-level AMR linear-wave decks.
"""

import math
import os
import re

import pytest

import test_suite.testutils as testutils
from test_suite.unit_tests.test_unit_energy_eos_guard_cpu import _athena, _deck

UNITS = {"units": {"length_cgs": "1.0"}}
EOS_TABLE = os.path.join("inputs", "ionmix", "al-imx-004.cn4")
TAB3T = {"nscalars": "1", "eos_mass_per_ion": "4.4804e-23"}  # Al ion mass [g]


def _tab3t_mhd():
    p = dict(TAB3T)
    p["eos_table"] = os.path.join(testutils._repo_root(), EOS_TABLE)
    return p


def _bin(variable, **extra):
    blk = {"file_type": "bin", "variable": variable, "dt": "0.01"}
    blk.update(extra)
    return {"output9": blk}


def _pdf(variable, variable_2):
    return {"output9": {"file_type": "pdf", "variable": variable,
                        "variable_2": variable_2, "nbin": "4", "nbin2": "4",
                        "bin_min": "0.1", "bin_max": "10.0", "bin2_min": "0.1",
                        "bin2_max": "10.0", "dt": "0.01"}}


def _merge(*dicts):
    out = {}
    for d in dicts:
        for blk, prm in d.items():
            out.setdefault(blk, {}).update(prm)
    return out


def _refused(src, fluid, eos, blocks, tag, message):
    rc, out = _athena(_deck(src, fluid, eos, blocks, tag))
    assert rc != 0, f"{tag}: run did not stop (#435)"
    assert message in out and "#435" in out, (
        f"{tag}: stopped (rc={rc}) without the #435 message '{message}'; output tail:\n"
        f"{out[-2000:]}")


def _runs(src, fluid, eos, blocks, tag):
    rc, out = _athena(_deck(src, fluid, eos, blocks, tag))
    assert rc == 0, f"{tag}: control failed (rc={rc}):\n{out[-2000:]}"
    dts = [float(x) for x in re.findall(r"dt=\s*([-+0-9.eE]+)", out)]
    assert dts, f"{tag}: no dt in the control output:\n{out[-2000:]}"
    for dt in dts:
        assert dt > 0.0 and math.isfinite(dt), f"{tag}: bad dt {dt}"


MHD = "inputs/lwave_mhd.athinput"
HYD = "inputs/lwave_hydro.athinput"
UNITS_MSG = "ism_cooling needs a <units> block"
IDEAL_T_MSG = "uses the ideal-gas temperature"


@pytest.mark.parametrize("fluid,src", [("mhd", MHD), ("hydro", HYD)])
def test_ism_cooling_needs_units(fluid, src):
    blk = {f"{fluid}_srcterms": {"ism_cooling": "true", "hrate": "0.0"}}
    _refused(src, fluid, "ideal", blk, f"ism_nounits_{fluid}", UNITS_MSG)
    _runs(src, fluid, "ideal", _merge(blk, UNITS), f"ism_units_{fluid}")


@pytest.mark.parametrize("name,params", [
    ("ism_cooling", {"ism_cooling": "true", "hrate": "0.0"}),
    ("rel_cooling", {"rel_cooling": "true", "crate_rel": "0.0"}),
])
def test_cooling_refused_with_tabulated_eos(name, params):
    blk = _merge({"mhd_srcterms": params, "mhd": _tab3t_mhd()}, UNITS)
    _refused(MHD, "mhd", "tabulated_3t", blk, f"{name}_tab3t", IDEAL_T_MSG)


def test_mhd_sgs_needs_energy_equation():
    _refused(MHD, "mhd", "isothermal", _bin("mhd_sgs"), "mhd_sgs_iso",
             "Output of 'mhd_sgs'")
    _runs(MHD, "mhd", "ideal", _bin("mhd_sgs"), "mhd_sgs_ideal")


def test_hydro_sgs_physics_check():
    _refused(MHD, "mhd", "ideal", _bin("hydro_sgs"), "hydro_sgs_mhd",
             "Output of 'hydro_sgs'")
    _refused(HYD, "hydro", "isothermal", _bin("hydro_sgs"), "hydro_sgs_iso",
             "Output of 'hydro_sgs'")
    _runs(HYD, "hydro", "ideal", _bin("hydro_sgs"), "hydro_sgs_ideal")


def test_pdf_variable_2_validated():
    rc, out = _athena(_deck(MHD, "mhd", "ideal", _pdf("mhd_wz", "temperature"),
                            "pdf_temperature"))
    assert rc != 0, "pdf variable_2 = temperature: run did not stop (#435)"
    assert "Variable 'temperature'" in out and "not a valid choice" in out, (
        f"pdf variable_2: stopped (rc={rc}) without the invalid-variable message:\n"
        f"{out[-2000:]}")
    _runs(MHD, "mhd", "ideal", _pdf("mhd_wz", "mhd_w_d"), "pdf_w_d")


def test_pdf_variable_2_single_field():
    _refused(MHD, "mhd", "ideal", _pdf("mhd_w_d", "mhd_bcc"), "pdf_group",
             "must each name a single field")
