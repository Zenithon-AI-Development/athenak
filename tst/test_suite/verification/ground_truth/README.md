# Ground-truth experimental data (Ellison MagLIF benchmarks 1-4)

The **Layer-1 experimental oracle** for the Ellison benchmark replications (PRD #106 /
arXiv:2504.10760). Per [ADR-0008](../../../../docs/adr/0008-verification-provenance-policy.md),
the binding ground truth for these benchmarks is the **experiment** — digitized or stated
data from the primary Sandia papers — never another code. FLASH / LASNEX / HYDRA values, if
ever stored, go in a datum's optional `secondary_reference` block and are **never** the
oracle.

Loaded and served by [`ground_truth_oracle.py`](../ground_truth_oracle.py); exercised by
[`test_verify_ground_truth_oracle_cpu.py`](../test_verify_ground_truth_oracle_cpu.py).

## Files (one per benchmark)

| File | Benchmark | Experiment | Primary source |
|------|-----------|------------|----------------|
| `b1_single_mode_mrt_sinars_2011.json` | B1 | single-mode MRT, Al liner | Sinars et al., Phys. Plasmas **18**, 056301 (2011), [10.1063/1.3560911](https://doi.org/10.1063/1.3560911) |
| `b2_multimode_mrt_mcbride_2012.json` | B2 | multi-mode MRT, Be liner | McBride et al., Phys. Rev. Lett. **109**, 135004 (2012), [10.1103/PhysRevLett.109.135004](https://doi.org/10.1103/PhysRevLett.109.135004); companion PoP **20**, 056309 (2013), [10.1063/1.4803079](https://doi.org/10.1063/1.4803079) |
| `b3_convergent_rm_knapp_2020.json` | B3 | converging Richtmyer–Meshkov | Knapp et al., Phys. Plasmas **27**, 092707 (2020), [10.1063/5.0013194](https://doi.org/10.1063/5.0013194) |
| `b4_icf_confinement_knapp_2017.json` | B4 | ICF confinement time | Knapp et al., Phys. Plasmas **24**, 042708 (2017), [10.1063/1.4981206](https://doi.org/10.1063/1.4981206) |

## Datum format

Each file is `{ "benchmark", "ellison_id", "title", "description", "primary_source",
"setup", "data": [ ... ] }`. Every entry in `data` is one observable the simulation must
reproduce and **must** carry full provenance (validated on load — a missing field is a
`ProvenanceError`, not a silent pass):

```jsonc
{
  "id": "min_radius",                    // unique within the benchmark
  "observable": "minimum fuel radius at stagnation",
  "kind": "scalar" | "curve_point" | "curve",  // B2 also has band / linear_law / points
  "value": 0.45,                         // omitted/null when pending digitization
  "unit": "mm",
  "confidence": "high" | "medium" | "low",
  "extraction_method": "stated scalar | digitized (WebPlotDigitizer) | pending_digitization (#NNN)",
  "oracle_kind": "experiment",           // MUST be the experiment (ADR-0008)
  "experimental_error":  { "value": 0.10, "kind": "relative", "basis": "..." },
  "digitization_error":  { "value": 0.0,  "kind": "absolute", "basis": "..." },
  "source": { "paper": "...", "figure": "...", "doi": "10.xxxx/..." },
  "secondary_reference": { "code": "FLASH", "value": 9.7 }   // optional, NEVER the oracle
}
```

* **Tolerance band** for a comparison is `max(experimental_error, digitization_error)`
  in absolute units (`kind: "relative"` is scaled by `|value|`). Each error carries a
  `basis` string saying where the bar came from (published value, inferred from
  significant figures, or a placeholder for a downstream issue) — **no fabricated
  tolerance without saying so.**
* **No fabricated data points.** A not-yet-digitized observable is committed as a
  `"status": "pending_digitization"` datum: full provenance (which paper/figure it will
  come from), `confidence: "low"`, and **no value**. Comparing it raises
  `PendingDatumError`. The Phase-C benchmark issues (#119–#122) digitize the curves and
  fill these in, flagging each digitized point's confidence.

## Current datum status

Read from the committed JSON files (the `status` field; a datum with no `status` is
treated as `extracted` by the loader). Only `pending_digitization` raises
`PendingDatumError` on compare.

| Benchmark | Datum `id` | `kind` | `status` | Value / points | Confidence |
|-----------|------------|--------|----------|----------------|------------|
| B1 | `single_mode_amplitude_growth` | curve | `digitized` (promoted from `pending_digitization` in #154) | 9 points (mm vs ns; re-extracted in #338) | low |
| B2 | `multimode_growth_fraction` | band | `digitized` (verbatim text) | band | high |
| B2 | `multimode_amplitude_law` | linear_law | `digitized` (printed fit law, Fig. 7a) | fit law | high |
| B2 | `multimode_wavelength_law` | linear_law | `digitized` (printed fit law, Fig. 7b) | fit law | high |
| B2 | `fig6_radii_vs_time_supporting` | points | `machine_extracted_needs_human_qc` | 4 points | low |
| B2 | `multimode_amplitude_growth` | curve | `pending_digitization` (#122) | none | low |
| B2 | `growth_fraction` | scalar | `stated` (range 0.05-0.15) | 0.10 | low |
| B3 | `rm_interface_velocity` | scalar | `extracted` (stated in text) | 19.5 km/s | high |
| B3 | `rm_transmitted_shock_velocity` | scalar | `extracted` (stated in text) | 26.7 km/s | high |
| B3 | `rm_shock_interface_velocity_ratio` | scalar | `extracted` (ratio of the two) | 1.369 | medium |
| B3 | `rm_growth_factor` | scalar | `extracted` (derived from stated values) | 4.8 | low |
| B3 | `rm_liner_trajectory` | curve | `digitized` (v3, #156) | 30 points | low |
| B3 | `rm_shock_trajectory` | curve | `digitized` (v3, #156) | 30 points | low |
| B4 | `min_radius` | scalar | (no field: extracted, stated) | 0.45 mm | high |
| B4 | `peak_density` | scalar | (no field: extracted, stated) | ~10 g/cc | medium |
| B4 | `confinement_time` | scalar | (no field: extracted; promoted from `pending_digitization` in #156) | 14 ns | medium |
| B4 | `inner_radius_trajectory` | curve | `digitized` (v3, #156) | 6 points | medium |

The only datum still `pending_digitization` is the B2 `multimode_amplitude_growth` curve
(McBride 2012 figure, #122). The B2 Fig. 6 supporting points still need human QC.

Which tests ASSERT against these datums and which only REPORT them (scorecard
`binding=False`) is recorded in [`docs/verification.md`](../../../../docs/verification.md).
At present the only simulation test with a binding experimental assert is
`cylindrical/test_verify_maglif_rm_si_gpu.py` (B3 `rm_growth_factor`, GPU only).
