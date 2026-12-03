"""Builds this project's "demo-convention" pairing across the three source datasets by
position: the i-th EMR bundle (filename order) <-> the i-th wearable subject folder (natural
order, S1, S2, ..., S10) <-> the i-th VCF sample column (file order), stored as patient-{i}.

This is the same arbitrary pairing the project has used since Phase 4 (see PROGRESS.md Known
Issues and src.governance.identity_mapping.DEMO_CONVENTION_DISCLAIMER). It is NOT a claim that
these are the same real person: the three datasets have disjoint, unrelated identities. This
module just replaces the hand-typed ID lists that used to encode it, so the pairing follows
whatever data is actually on disk instead of being capped at 5 patients.
"""

from dataclasses import dataclass, field

from src.emr_pipeline import PIPELINE_VERSION as EMR_PIPELINE_VERSION
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.genomics_pipeline.vcf_loader import discover_vcf, load_samples
from src.wearable_pipeline.signal_loader import discover_subjects

MAPPING_METHOD = "demo-convention"


@dataclass
class DemoPairing:
    mappings: list[dict]  # orchestrate_twins_for_cohort()'s id_mappings shape
    source_counts: dict[str, int]  # how many source IDs each domain had available
    unpaired: dict[str, list[str]] = field(default_factory=dict)  # left over per domain


def pair_source_ids(
    emr_ids: list[str],
    wearable_ids: list[str],
    genomic_ids: list[str],
    n_patients: int | None = None,
) -> DemoPairing:
    """Pairs three already-ordered ID lists by position. The cohort size is the shortest list
    (a twin needs all three domains), optionally capped further by `n_patients`."""
    available = min(len(emr_ids), len(wearable_ids), len(genomic_ids))
    if n_patients is not None:
        if n_patients < 1:
            raise ValueError(f"n_patients must be >= 1, got {n_patients}")
        if n_patients > available:
            raise ValueError(
                f"Asked for {n_patients} patients but only {available} can be paired "
                f"(EMR={len(emr_ids)}, wearable={len(wearable_ids)}, genomic={len(genomic_ids)})"
            )
    size = available if n_patients is None else n_patients

    mappings = [
        {
            "patient_id": f"patient-{i + 1}",
            "emr_patient_id": emr_ids[i],
            "wearable_subject_id": wearable_ids[i],
            "genomic_sample_id": genomic_ids[i],
        }
        for i in range(size)
    ]
    return DemoPairing(
        mappings=mappings,
        source_counts={"emr": len(emr_ids), "wearable": len(wearable_ids), "genomic": len(genomic_ids)},
        unpaired={
            "emr": emr_ids[size:],
            "wearable": wearable_ids[size:],
            "genomic": genomic_ids[size:],
        },
    )


def discover_source_ids(
    emr_raw_dir: str = "data/raw/emr",
    wearable_raw_dir: str = "data/raw/wearable",
    genomics_raw_dir: str = "data/raw/genomics",
) -> dict[str, list[str]]:
    """Each domain's source IDs, in the order the pipelines themselves discover them. A
    missing/empty directory yields an empty list rather than raising, so a caller can report
    every missing input at once."""
    emr_ids = [
        load_patient_bundle(p, EMR_PIPELINE_VERSION).patient_id for p in discover_patient_bundles(emr_raw_dir)
    ]
    try:
        wearable_ids = discover_subjects(wearable_raw_dir)
    except FileNotFoundError:
        wearable_ids = []
    try:
        genomic_ids = load_samples(discover_vcf(genomics_raw_dir))
    except FileNotFoundError:
        genomic_ids = []
    return {"emr": emr_ids, "wearable": wearable_ids, "genomic": genomic_ids}


def build_demo_pairing(
    emr_raw_dir: str = "data/raw/emr",
    wearable_raw_dir: str = "data/raw/wearable",
    genomics_raw_dir: str = "data/raw/genomics",
    n_patients: int | None = None,
) -> DemoPairing:
    ids = discover_source_ids(emr_raw_dir, wearable_raw_dir, genomics_raw_dir)
    return pair_source_ids(ids["emr"], ids["wearable"], ids["genomic"], n_patients=n_patients)
