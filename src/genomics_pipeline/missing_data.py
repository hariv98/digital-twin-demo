"""Flags missing genotype calls in a sample's variant table -- detection only, never imputation.
`imputed` is always `False`: `vcf_loader.load_variant_table()` already represents a missing
genotype ("./." or similar) as `NaN` in that sample's dosage column (see its own docstring) --
this module only counts and reports those, it never fills one in with an inferred value.

Deliberately not fed to the fusion layer's prompt -- see src/emr_pipeline/missing_data.py's
module docstring for the same boundary, which applies identically here.
"""

import pandas as pd


def detect_missing_genomics_data(sample: str, variant_table: pd.DataFrame) -> dict:
    """{"missing": [...], "flagged": bool, "imputed": False}. Flags: this sample's variant
    genotype column has one or more `NaN` (missing-call) entries, counted against the table's
    total variant count."""
    missing: list[str] = []

    if sample in variant_table.columns:
        total = len(variant_table)
        missing_calls = int(variant_table[sample].isna().sum())
        if missing_calls:
            missing.append(f"{missing_calls} of {total} variant genotype calls missing for this sample")

    return {"missing": missing, "flagged": bool(missing), "imputed": False}
