# Progress

## Current Phase

Phase 16E -- Clinician-facing redesign: final verification (project handed over from
Ishwarya to Hari) -- complete; the paid Ask sweep carried over from 16B is still deferred

## Status

Phase 16 is a new, separately-scoped initiative (clinician-facing UI redesign + per-patient
"Ask" question answering) building on top of Phases 13-15, broken into five sub-phases (A-E)
per an explicit plan the user approved before any code was written. Phases 16A-16E are
complete: full suite 302/302 in Docker, Docker 3-scenario check passed, and a real-browser
click-through by the user on 2026-12-14 (patient-1: Summary, Timeline, AI insights, Advanced --
all worked), with no Claude API calls made. Still outstanding: the paid Ask sweep (carried over
from 16B), and a browser check of the Ask tab itself -- see Phase 16E's completed notes below
and Next Steps.

Starting this phase, the testing workflow also changed per explicit user instruction: slow
tests (ones that run a real ML pipeline) are now marked `@pytest.mark.slow` and skippable with
`-m "not slow"` during development; `pytest-xdist` is installed for parallel runs; Docker
verification is deferred to the final sub-phase (16E) rather than repeated every sub-phase; and
the full suite (including slow tests) still runs once before every commit, with the privacy/
no-names/citation-whitelist tests always run regardless. See the Phase 16C completed section
below for the full detail on what got marked and why.

| Phase | Name | Status |
|---|---|---|
| 0 | Project scaffolding | Complete |
| 1 | EMR pipeline | Complete |
| 2 | Wearable pipeline | Complete |
| 3 | Genomics pipeline | Complete |
| 4 | Digital Twin Abstraction Layer | Complete |
| 5 | Generative Semantic Fusion Layer | Complete |
| 6 | Governance Layer | Complete |
| 7 | API + Demo UI | Complete |
| 8 | Final Review | Complete |
| 9 | Clinical-language hypotheses (refinement) | Complete |
| 10 | Deployment: bake in the demo database (refinement) | Complete |
| 11 | Deployment: Render Blueprint (refinement) | Complete |
| 12 | Adopt Alembic for schema migrations (refinement) | Complete |
| 13 | Query/trace layer (refinement) | Complete |
| 14 | Missing-data detection (refinement) | Complete |
| 15 | Identity-mapping table (refinement) | Complete |
| 16A | Clinician redesign -- data foundation (refinement) | Complete |
| 16B | Clinician redesign -- patient Q&A backend (refinement) | Complete |
| 16C | Clinician redesign -- new read endpoints (refinement) | Complete |
| 16D | Clinician redesign -- UI redesign (refinement) | Complete |
| 16E | Clinician redesign -- final verification (refinement) | Complete (paid Ask sweep deferred) |

## Completed

**Phase 0 -- Project scaffolding**
- [x] Git repository initialized (`main` branch), local `user.name` / `user.email` configured
- [x] Folder structure created: `data/raw/`, `data/processed/`, `src/emr_pipeline/`,
      `src/wearable_pipeline/`, `src/genomics_pipeline/`, `src/digital_twin/`, `src/fusion_layer/`,
      `src/governance/`, `src/db/`, `api/`, `app/`, `tests/`, `docker/`
- [x] SQLAlchemy database layer (`src/db/session.py`, `src/db/base.py`) reading `DATABASE_URL` from
      the environment, defaulting to `sqlite:///data/processed/twin.db`; switching to PostgreSQL
      later requires only an env var change
- [x] `docker/Dockerfile` packaging the app; `docker-compose.yml` running it with `./data` mounted
      as a volume so the SQLite file persists outside the container
- [x] Commented-out `postgres` service block in `docker-compose.yml` as a migration placeholder
      (not active)
- [x] `chromadb` added to `requirements.txt` for later use as the embedding/vector store (not wired
      up yet)
- [x] `requirements.txt` covering current and future-phase dependencies
- [x] `tests/test_app_startup.py` -- confirms the app starts and connects to the database
- [x] `README.md`, `CLAUDE.md`, `.env.example`, `.gitignore`, `.dockerignore`

**Phase 1 -- EMR pipeline** (architecture doc Section 3.1), for 5 Synthea synthetic patients
- [x] `src/emr_pipeline/fhir_loader.py` -- Stage 1 (interoperability mapping). Reads Synthea FHIR
      R4 Bundle JSON from `data/raw/emr/`, normalizes Condition/MedicationRequest/Observation into
      `ClinicalEvent`s, decodes free-text `DocumentReference` notes (base64), and optionally merges
      narrative text parsed from a matching C-CDA XML in `data/raw/emr_notes/` (`ccda_loader.py`)
- [x] `src/emr_pipeline/deidentify.py` -- Stage 2 (de-identification), runs before anything
      downstream touches the data:
      - drops PHI-bearing structured fields (`name`, `birthDate`, `address`, `telecom`,
        `identifier`) and PHI-bearing extensions (`mothersMaidenName`, `birthPlace`) from the
        Patient resource
      - a deny-list scrubber redacts literal occurrences of the patient's own known identifiers in
        free text -- added after finding Synthea's digit-suffixed synthetic names (e.g. "Del587")
        aren't reliably caught by general-purpose NER
      - Presidio (`AnalyzerEngine` + `AnonymizerEngine`, `en_core_web_lg`) runs as a second, broader
        pass over the same text (PERSON, DATE_TIME, PHONE_NUMBER, US_SSN, LOCATION, etc.)
- [x] `src/emr_pipeline/nlp_extraction.py` -- Stage 3 (clinical NLP extraction). Pre-trained
      Bio_ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`, no fine-tuning). Candidate medication/
      diagnosis/symptom spans come from lexicon matching (medication and diagnosis terms drawn from
      the patient's own structured FHIR data, plus a generic symptom vocabulary); ClinicalBERT
      encodes the containing sentence for each match, so its forward pass does real work
      (contextual embeddings) rather than standing in for a token-classification head the base
      model doesn't have
- [x] `src/emr_pipeline/timeline_builder.py` -- Stage 4 (temporal alignment). Merges structured +
      note-derived events, sorts chronologically
- [x] `src/emr_pipeline/embedding.py` -- Stage 5 (embedding generation). Mean-pools per-event
      Bio_ClinicalBERT embeddings (Deep-Patient style) into a fixed 768-dim clinical state vector
      per patient
- [x] `src/emr_pipeline/pipeline.py` -- orchestrates all five stages; every function threads
      `patient_id` and `pipeline_version` through its inputs/outputs for traceability
- [x] `tests/test_emr_pipeline.py` -- for all 5 patients: non-empty/correctly-shaped clinical state
      vector, traceability fields present on every event, and no PHI fields remain after
      de-identification (checked against each patient's actual raw identifiers, not just a generic
      NER re-scan)
- [x] `data/raw/emr/` (5 Synthea FHIR bundles), `data/raw/emr_notes/` (matching C-CDA XML, same
      generation run), `data/raw/emr_metadata/` (Synthea's hospital/practitioner metadata, not
      patient records -- kept out of the pipeline's input directory)

**Phase 2 -- Wearable pipeline** (architecture doc Section 3.2), for 5 subjects (S1-S5) of the
Wearable Exam Stress Dataset (Empatica E4 exports, 3 sessions each: Final/Midterm 1/Midterm 2)
- [x] `src/wearable_pipeline/signal_loader.py` -- reads each session's HR/EDA/BVP/TEMP channels
      (each with its own start time -- Empatica's HR channel starts ~10s after the others) and
      tags.csv event markers. IBI.csv (Empatica's onboard beat detector) is read but not used for
      HRV (see feature_extraction.py)
- [x] `src/wearable_pipeline/preprocessing.py` -- Stage 1. Per-channel Butterworth filtering
      (SciPy) with physiologically appropriate cutoffs (BVP bandpass 0.5-8Hz, EDA/TEMP/HR lowpass);
      normalization is applied later to extracted *feature* vectors rather than raw signal, so
      NeuroKit2's physically-calibrated processing downstream still sees real units
- [x] `src/wearable_pipeline/segmentation.py` -- Stage 2. Windows are centered on tags.csv
      timestamps where present (mostly "Midterm 1" sessions); where a session has no tags (most
      "Final" sessions), the session's own start/end stand in as the onset/resolution boundary
- [x] `src/wearable_pipeline/feature_extraction.py` -- Stage 3. NeuroKit2 HRV (MeanNN/SDNN/RMSSD)
      via `ppg_process`/`hrv_time` run directly on raw BVP -- not on IBI.csv, which turned out too
      sparse (median ~2s gaps between detected beats, with multi-minute dropouts) for reliable
      interval statistics -- plus EDA tonic/phasic/SCR-count (`eda_process`) and simple temp/HR
      stats, one feature vector per 60s sub-interval of each window
- [x] `src/wearable_pipeline/model.py` -- Stage 4. A small single-layer PyTorch LSTM (16 hidden
      units) mapping a window's feature sequence to a sigmoid activation score ("ouch meter").
      This dataset has no real pain/symptom self-reports to train against (it's exam stress, not
      pain), so the training target is a heuristic composite autonomic-activation index (elevated
      HR, suppressed HRV, elevated EDA, z-scored across the cohort) -- the LSTM genuinely learns to
      approximate that target from the raw sequence rather than just recomputing it. One model is
      trained across the whole 5-subject cohort, not one per patient, per the architecture doc's
      "same time-series model, trained against patient-reported labels" framing
- [x] `src/wearable_pipeline/embedding.py` -- Stage 5. Mean-pools each patient's per-window LSTM
      hidden states into a fixed 16-dim wearable-derived physiological state profile, alongside the
      ordered list of windows (the longitudinal ouch-meter trajectory)
- [x] `src/wearable_pipeline/pipeline.py` -- orchestrates all five stages across all subjects/
      sessions; `patient_id`/`pipeline_version` threaded through every `WearableWindow`/
      `WearableProfile`, same convention as Phase 1
- [x] `tests/test_wearable_pipeline.py` -- for all 5 subjects: pipeline runs end-to-end without
      errors, every window's activation score is a valid probability in [0, 1], traceability
      fields present throughout
- [x] `data/raw/wearable/` populated locally with the 5-subject dataset, but -- unlike
      `data/raw/emr/` -- gitignored rather than committed: ~165MB of raw CSVs (23.7M lines) was a
      big enough jump from Phase 1's ~16MB that it warranted asking rather than assuming the same
      precedent applied. See README.md's "Wearable data" section for how to re-populate it

**Phase 3 -- Genomics pipeline** (architecture doc Section 3.3), for 5 VCF sample columns
(`HG00096`/`HG00097`/`HG00099`/`HG00100`/`HG00101`). **Correction (Phase 4):** these are *not*
the same patient identities as the 5 EMR patients or 5 wearable subjects -- see Phase 4's
completed notes below for why and how orchestration handles it.
- [x] `src/genomics_pipeline/vcf_loader.py` -- reads sample IDs and a per-variant, per-sample
      genotype dosage table from a single VCF discovered by extension (`*.vcf`/`*.vcf.gz`) under
      `data/raw/genomics/`; resolves the discovered path to absolute so it survives the
      working-directory changes of the PLINK/SnpEff subprocess calls downstream
- [x] `src/genomics_pipeline/config.py` -- resolves the PLINK and SnpEff binaries (PATH, then
      `PLINK_BIN`/`SNPEFF_BIN` env var overrides, then a local conda env fallback); SnpEff stands in
      for ANNOVAR (gated behind manual registration, no package-manager install path)
- [x] `src/genomics_pipeline/annotation.py` -- Stage 1 (variant annotation). Shells out to SnpEff
      (GRCh37.75) to label each variant with gene/functional consequence
- [x] `src/genomics_pipeline/gwas.py` -- Stage 2 (GWAS) and Stage 3 (population stratification), both
      via PLINK: `--assoc` against a synthetic alternating case/control phenotype (this cohort has no
      real clinical trait to test against) and `--pca` for ancestry components. With 5 samples the
      association test is statistically underpowered by construction -- illustrative of pipeline
      mechanics, not evidence of real association
- [x] `src/genomics_pipeline/pathway_aggregation.py` -- Stage 4 (pathway-level aggregation) via
      gseapy's `gp.enrich()` (hypergeometric over-representation, not permutation-based ranked GSEA --
      too few annotated genes here for that to be stable) against `pain_pathways.gmt`, a small
      KEGG-derived gene-set collection (inflammation, nociception, drug metabolism) fetched once from
      Enrichr's KEGG_2021_Human library. Handles gseapy returning `[]` instead of an empty DataFrame
      when none of the hit genes overlap any pathway gene set at all (as opposed to overlapping some
      pathways but not others) -- the case this project's tiny synthetic VCF actually hits
- [x] `src/genomics_pipeline/embedding.py` -- Stage 5. Builds each patient's genomic pathway profile
      vector (pathway enrichment scores + ancestry PCs)
- [x] `src/genomics_pipeline/pipeline.py` -- orchestrates all five stages; resolves `work_dir` to an
      absolute path up front so the PLINK output-file chain (bed/pheno/assoc/eigenvec paths, all
      derived from `work_dir`) stays consistent across the subprocess calls that change `cwd`
- [x] `tests/test_genomics_pipeline.py` -- PLINK runs and PCA covers all 5 samples, gseapy runs
      without error, all 5 samples processed, pathway-score vector shape and traceability fields
      correct per sample
- [x] `data/raw/genomics/5patients_test.vcf.gz` -- a small hand-crafted, valid VCF (10 variants on
      chr21, real VCF 4.2 format, BGZF-compressed, synthetic genotypes) for the same 5 sample IDs
      used elsewhere in this phase. **Not real 1000 Genomes data.** The public 1000 Genomes FTP
      mirrors were unreachable and a guessed GitHub test-file fallback also failed, so this
      hand-crafted substitute exercises the pipeline mechanics (VCF parsing, PLINK GWAS/PCA, SnpEff
      annotation, gseapy enrichment) end-to-end without making any claim about real genetic
      association or ancestry for these sample IDs

**Phase 4 -- Digital Twin Abstraction Layer** (architecture doc Section 4, "Layer 2"), combining
each patient's three Layer 1 embeddings into one versioned, traceable record -- concatenation and
storage only, no reasoning/prediction/transformation, per the doc's explicit scope boundary for
this layer
- [x] `src/digital_twin/models.py` -- `DigitalTwin` SQLAlchemy model, one row per patient per
      version (`UniqueConstraint("patient_id", "version")`). Each domain gets its own embedding
      column *and* its own `..._pipeline_version` column (`emr_embedding`/`emr_pipeline_version`,
      `genomic_embedding`/`genomic_pipeline_version`, `wearable_embedding`/
      `wearable_pipeline_version`) so every twin component stays traceable to its source domain
      and the pipeline version that produced it, per the doc's Layer 2 design-choice table.
      Embeddings stored as JSON (`list[float]`) rather than raw binary -- portable across SQLite
      and the Postgres migration path with no code changes, matching `src/db/`'s existing
      `DATABASE_URL`-only-swap convention
- [x] `src/digital_twin/assembly.py` -- `assemble_and_store_twin()` takes a patient's three
      already-computed embeddings (plus each one's pipeline_version) and writes a new row with
      `version` = that patient's current highest version + 1 (1 for a first twin). Never updates
      or deletes a prior row -- every previously assembled twin for a patient stays queryable
      exactly as it was. Deliberately takes the three embeddings as direct arguments rather than
      invoking the EMR/wearable/genomics pipelines itself, keeping this layer decoupled from how
      each Layer 1 pipeline is actually invoked (batch cohort run vs. per-patient), matching the
      doc's "batch/retrospective" update-frequency design choice
- [x] `src/digital_twin/retrieval.py` -- `get_twin()` (full record, latest version by default or
      a specific `version`) and `get_twin_domain()` (one domain's embedding + pipeline_version
      only, `domain` in `{"emr", "genomic", "wearable"}`, raises on an unrecognized domain)
- [x] `tests/test_digital_twin.py` -- against an isolated in-memory SQLite DB (not the project's
      real `data/processed/twin.db`): a stored twin contains all three embeddings correctly
      labeled by source and pipeline_version; assembling a second version for the same patient
      leaves the first version's row unchanged and queryable (both rows coexist, latest-version
      lookup returns the newer one); domain-filtered retrieval returns only the requested
      domain's embedding/pipeline_version, no keys from the other two domains; unknown-domain and
      unknown-patient edge cases
- [x] `src/digital_twin/orchestrate.py` -- runs the three Layer 1 pipelines for one patient and
      calls `assemble_and_store_twin()` with their outputs. Surfaced a real data problem while
      building this: the EMR (Synthea), wearable (Exam Stress Dataset), and genomics (this
      demo's VCF) source datasets are three independent public datasets with **disjoint patient
      ID spaces** -- a Synthea `Patient.id` UUID, a wearable subject folder name ("S1".."S5"),
      and a VCF sample column ("HG00096" etc.) never refer to the same real person, so there is
      no natural shared `patient_id` across domains (see the corrected Phase 3 note above, which
      previously claimed otherwise). Asked the user how to handle this; the decision was to *not*
      pretend a unified ID exists: `orchestrate_twin_for_patient()` takes each domain's source ID
      explicitly (`emr_patient_id`, `wearable_subject_id`, `genomic_sample_id`) plus the
      `patient_id` to store the resulting twin under, so the correspondence is always an explicit
      choice made by the caller, never inferred by this module
- [x] `orchestrate_twins_for_cohort()` -- assembles twins for a list of explicit ID-mapping dicts,
      running the wearable and genomics pipelines exactly once and reusing their output for every
      mapping, rather than once per patient -- both are inherently cohort-level (one LSTM trained
      across all wearable subjects; GWAS/PCA/pathway enrichment computed across the whole VCF), so
      re-running them per patient would redundantly retrain/recompute the same cohort-wide result
- [x] `tests/test_digital_twin_orchestrate.py` -- end-to-end (no mocking, same convention as the
      other pipeline test files): runs the real EMR/wearable/genomics pipelines for one explicit
      ID triple and confirms the stored twin has all three embeddings at their expected
      dimensions, labeled with the correct pipeline_version, and round-trips correctly through
      `get_twin()`
- [x] Ran `orchestrate_twins_for_cohort()` for all 5 patients against the project's real
      `data/processed/twin.db`, with an explicit positional pairing across the three ID spaces
      declared at the call site (patient-1..5 <-> first..fifth EMR bundle <-> S1..S5 <->
      HG00096/97/99/100/101) -- an arbitrary demo convention, not a real identity claim. All 5
      twins stored at version 1 with correctly-dimensioned embeddings from all three domains
      (EMR 768, genomic 15, wearable 16) and correct per-domain pipeline_versions; verified via
      both `get_twin()` and `get_twin_domain()` for every patient and domain

**Phase 5 -- Generative Semantic Fusion Layer** (architecture doc Section 5, "Layer 3"), which
"performs cross-modal reasoning but never touches raw EMR text, genomic sequences, or physiological
signals directly -- it consumes only the structured embeddings produced by Layer 1"
- [x] `src/fusion_layer/formatting.py` -- `format_patient_summary()`/`format_cluster_summary()`
      turn one or more `DigitalTwin` rows into structured prompt text: per-domain summary
      statistics (dimensionality, L2 norm, mean, std) and traceability labels
      (`pipeline_version`, `embedding_id`) only, never the embeddings' own raw values (dumping
      hundreds of floats into a prompt isn't "structured text" the reasoning engine can use
      anyway) and never any raw domain data (which `DigitalTwin` rows never contain to begin
      with). `embedding_id()` (`"{patient_id}:v{version}:{domain}"`) is the canonical ID reused
      across chromadb entries, prompt text, and a hypothesis's `source_embedding_ids`, so all
      three can be cross-referenced
- [x] `src/fusion_layer/clustering.py` -- `cluster_twins()`: scikit-learn `KMeans` over each
      patient's concatenated (EMR+genomic+wearable) embedding -- the digital twin's own
      definition (architecture doc Section 4) -- standardized per-feature first so EMR's 768
      dimensions don't swamp genomic's ~15 and wearable's 16 in the distance metric.
      `n_clusters` capped at the sample count
- [x] `src/fusion_layer/vector_store.py` -- `upsert_twin_embeddings()`/`query_similar()`: each
      twin's three domain embeddings stored in chromadb via `PersistentClient` at
      `data/processed/chroma_db/` (gitignored, matches the doc's Section 9 "Digital Twin
      Layer | Storage | Versioned feature store / vector store" line), one collection per
      domain since EMR/genomic/wearable have different dimensionality and a chromadb
      collection expects uniform dims. Entries keyed by `embedding_id()`, so
      re-upserting a twin version is idempotent
- [x] `src/fusion_layer/reasoning.py` -- `generate_hypothesis()`: calls the real Claude API
      (`anthropic` SDK, `ANTHROPIC_API_KEY` read from `.env` via `get_anthropic_client()`,
      never hardcoded -- see Known Issues for a near-miss on this). Output forced into
      `HYPOTHESIS_JSON_SCHEMA` (`subgroup_trait`, `supporting_evidence`, `confidence`,
      `source_embedding_ids`) via Claude's tool-use API with `tool_choice` pinned to a single
      `record_hypothesis` tool, matching the doc's "Structured output enforcement" component.
      The prompt supplies a whitelist of candidate `source_embedding_ids` (the cluster's real
      chromadb entries) and `generate_hypothesis()` rejects (raises `ValueError`) any response
      citing an ID outside that whitelist -- a hallucinated ID would silently break the doc's
      "Traceability layer" guarantee ("Links every generated hypothesis back to the specific
      embedding evidence that produced it"), so it's enforced in code, not just prompted for.
      `_call_claude()` wraps the actual API call in `tenacity`-based retry with exponential
      backoff, retrying only transient failures (`APIConnectionError`, `APITimeoutError`,
      `RateLimitError`, `InternalServerError`) and never authentication/validation errors,
      which would just fail identically on every retry
- [x] `src/fusion_layer/models.py` -- `Hypothesis` SQLAlchemy model: `subgroup_trait`,
      `supporting_evidence` (JSON list), `confidence`, `source_embedding_ids` (JSON list) --
      `store_hypothesis()` re-validates against `HYPOTHESIS_JSON_SCHEMA` defensively before
      inserting, rather than trusting every caller already validated its input
- [x] `src/fusion_layer/pipeline.py` -- `run_fusion_layer_for_cohort()` orchestrates all of the
      above for a cohort: cluster twins, upsert every member's embeddings into chromadb,
      format each cluster, generate + store one hypothesis per cluster
- [x] `tests/test_fusion_layer.py` (12 tests) -- formatting labels every domain and never
      contains raw embedding values; clustering groups synthetically-separated patients
      correctly and caps `n_clusters`; chromadb upsert/query round-trips; `generate_hypothesis()`
      returns schema-valid JSON from a **mocked** Claude client (no live key needed to run the
      suite) and rejects both schema violations and hallucinated `source_embedding_ids`;
      `_call_claude()`'s retry logic verified directly (retries transient errors, does not retry
      `AuthenticationError`); every stored hypothesis has at least one traceable
      `source_embedding_id`, checked both right after storage and after a fresh query
- [x] Verified live against the real API (not just the mocked test suite): one direct
      `generate_hypothesis()` call, then a full `run_fusion_layer_for_cohort()` run against the
      5 real digital twins in `data/processed/twin.db` (Phase 4's output) -- 2 clusters,
      2 hypotheses stored, all 15 domain embeddings (5 patients x 3 domains) upserted into
      chromadb, every hypothesis's `source_embedding_ids` traced back to real chromadb entries
      (9 refs on one hypothesis, 6 on the other)
- [x] Found and fixed a real near-miss before starting this phase: `.env.example` (the
      template file meant to be committed to git) had been locally modified, uncommitted, to
      contain what looked like a real `ANTHROPIC_API_KEY` value, not a placeholder -- the
      committed version and the actual `.env` (gitignored) were both still empty/correct. Flagged
      it rather than continuing; the user moved the key to `.env` and cleared `.env.example`
      before this phase's work resumed. No leaked key ever reached git history

**Phase 6 -- Governance Layer** (architecture doc Section 7, cross-cutting): "Audit & traceability |
Every transformation and generative output is logged for post hoc review", "PHI separation", and
"Bias monitoring"
- [x] `src/governance/models.py` -- `AuditLogEntry` SQLAlchemy model: `timestamp`, `patient_id`
      (nullable -- a handful of actions are cohort-level, not about one patient), `pipeline_stage`,
      `action`, `source_file`, `pipeline_version`
- [x] `src/governance/audit.py` -- `log_audit_event()`: writes one row. If no `db` session is
      passed, opens its own short-lived session against the project's real database and, on that
      fallback path, lazily creates `audit_log` (`checkfirst=True`, idempotent) if it doesn't
      exist yet -- so every pipeline function below could call this with a single added line, no
      caller needed to separately provision the table or thread a session through first (this
      caught a real bug during development: without the lazy-create, adding this call broke the
      *existing*, unmodified `test_emr_pipeline.py`/`test_wearable_pipeline.py`/
      `test_genomics_pipeline.py`, none of which pass a `db`, since `audit_log` didn't exist yet
      in `data/processed/twin.db`)
- [x] Wired into every Phase 1-5 pipeline entry point -- one added `log_audit_event()` call at
      the end of each, no existing pipeline logic duplicated or changed:
      - `run_emr_pipeline_for_patient()` (`src/emr_pipeline/pipeline.py`) -- one row per patient
      - `run_wearable_pipeline()` (`src/wearable_pipeline/pipeline.py`) -- one row per subject
        (after the shared cohort-level LSTM training/scoring, since the doc's audit granularity
        is per-patient even though the underlying model run is cohort-wide)
      - `run_genomics_pipeline()` (`src/genomics_pipeline/pipeline.py`) -- one row per sample
        (same reasoning: cohort-level PLINK/SnpEff/gseapy run, per-sample audit rows)
      - `assemble_and_store_twin()` (`src/digital_twin/assembly.py`) -- one row per twin version,
        `pipeline_version` recorded as all three source pipeline versions joined
        (`"emr=...;genomic=...;wearable=..."`, since one twin draws on three)
      - `store_hypothesis()` (`src/fusion_layer/reasoning.py`) -- one row per patient actually
        cited in the hypothesis's `source_embedding_ids` (parsed from the
        `"{patient_id}:v{version}:{domain}"` IDs), `pipeline_version` set to the Claude model used
      - Each of `run_emr_pipeline_for_patient`/`run_wearable_pipeline`/`run_genomics_pipeline`
        gained an optional `db: Session | None = None` parameter (default preserves every
        existing call site's behavior unchanged); `assemble_and_store_twin`/`store_hypothesis`
        already took `db` as a required parameter from Phase 4/5, so no signature change there
      - Avoided a real circular-import hazard while wiring this up: `src/governance/phi_check.py`
        needs to import from `src.emr_pipeline` (reusing its PHI definitions), while
        `src.emr_pipeline`'s pipeline functions need to import `log_audit_event` from
        `src.governance` -- eagerly importing `phi_check` at `src/governance/__init__.py`'s top
        level would make the two packages import each other. Fixed by not importing `phi_check`
        at the package root (only `audit.py`/`fairness_check.py`/`models.py`, none of which
        depend on any other phase); callers needing PHI checking import
        `from src.governance.phi_check import ...` directly. Verified with several import
        orderings, not just the one that happened to work first
- [x] `src/emr_pipeline/deidentify.py` -- renamed the module-private `_get_engines()` to a
      public `get_presidio_engines()` so `phi_check.py` can reuse the same cached
      (`@lru_cache`) Presidio engine instance rather than constructing (and loading
      `en_core_web_lg` into) a second one
- [x] `src/governance/phi_check.py` -- `check_demographics_for_phi()`/`check_notes_for_phi()`/
      `check_patient_record_for_phi()`: reuses Phase 1's own PHI definitions
      (`PHI_DEMOGRAPHIC_FIELDS`, `PHI_EXTENSION_URLS`, `PHI_ENTITIES`) and cached Presidio engine
      rather than redefining what counts as PHI a second time. Demographics check: any
      `PHI_DEMOGRAPHIC_FIELDS` key or `PHI_EXTENSION_URLS` extension still present should have
      been dropped outright by Phase 1's `scrub_demographics()`. Notes check: a fresh Presidio
      re-scan of already-processed note text for the same `PHI_ENTITIES` -- independent of, not a
      re-run of, Phase 1's own deny-list-plus-Presidio de-identification
- [x] `src/governance/fairness_check.py` -- `check_subgroup_fairness()`: a fairlearn `MetricFrame`
      computing a metric per subgroup plus the max difference/ratio across subgroups -- the
      standard subgroup-disparity summary fairlearn provides out of the box. Explicitly a stub, not
      a validated bias finding: this project's 5-patient cohort is definitionally too small for
      any subgroup statistic to mean anything (one patient's value alone can swing a whole
      subgroup's mean); `n_per_group`/`small_sample_warning` (vs. a documented
      `MIN_MEANINGFUL_GROUP_SIZE` floor) surface that limitation explicitly rather than silently
      reporting numbers a reader could mistake for meaningful. No ground-truth outcome labels
      exist in this demo either, so `y_true` defaults to `y_pred` itself and the demonstration
      metric is a plain per-group mean -- real usage means wiring in real outcome
      labels/predictions and real demographic strata (age, sex, ancestry, severity, per the doc)
      once cohort size is large enough
- [x] `tests/test_governance.py` (9 tests) -- one audit-log-entry test per Phase 1-5 pipeline
      entry point (EMR/wearable/genomics run for real, digital twin assembly and fusion layer
      hypothesis generation use lightweight/mocked inputs matching each phase's own test
      convention); PHI check flags a deliberately-inserted PHI value and passes on clean
      synthetic data; a third, stronger PHI check test runs the real EMR pipeline end-to-end and
      confirms no *actual* patient identifier leaked into any check finding (see below for why it
      doesn't assert zero findings); fairness check stub runs and correctly flags the small-sample
      warning
- [x] A real, interesting finding surfaced while writing the third PHI check test: Presidio's
      fresh re-scan of already-de-identified note text flagged a literal `http://snomed.info/sct`
      coding-system URL as `PERSON`, repeatedly -- not real PHI. Root cause: Phase 1's own
      anonymization already replaced nearby content with placeholder tags like `<US_SSN>`/
      `<DATE_TIME>`, and those placeholder tags change the surrounding text enough to trigger a
      *new* false-positive NER match that wasn't present in the original pass (confirmed by
      inspecting the actual note text: `'...Code: http://snomed.info/sct <US_SSN>. Start:...'`).
      This is the independent post-hoc check correctly re-verifying downstream output -- exactly
      what it's for -- not a bug in `phi_check.py` or in Phase 1's de-identification. Left the
      check's logic as-is (a faithful reuse of Presidio/Phase 1's PHI definitions) rather than
      adding suppression logic to hide it; the test instead asserts that no finding's flagged text
      matches this patient's actual known identifiers, which passes. See Known Issues.

**Phase 7 -- API + Demo UI**: read-only FastAPI access to the digital twin store (Phase 4) and the
fusion layer's generated hypotheses (Phase 5), plus a Streamlit UI over that API -- "the doctor-
facing view" the task described. Nothing in either layer runs a pipeline or calls the Claude API on
request; both only ever serve/display already-computed, already-stored data
- [x] `api/schemas.py` -- Pydantic response models kept separate from routing logic:
      `FullTwinResponse` (nests each domain's `pipeline_version`+`embedding` under its own key,
      so a domain-filtered response is structurally a strict subset of the full-twin response,
      not just conventionally one), `DomainResponse` (`patient_id`, `version`, `domain`,
      `pipeline_version`, `embedding` -- no field that could ever carry another domain's data),
      `HypothesisResponse`/`HypothesesResponse`, `PatientsResponse`
- [x] `api/main.py` -- `GET /patients` (every patient_id with a stored twin -- what the UI's
      picker populates itself from), `GET /patient/{id}/full-twin`, `GET /patient/{id}/{emr,
      genomic,wearable}` (404 if no twin exists for that patient), `GET /patient/{id}/hypotheses`
      (200 + empty list for a patient with none -- that's a valid result, not an error). A
      `lifespan` handler now calls `Base.metadata.create_all(bind=engine)` on startup -- the API
      is the first part of the running application (as opposed to a test fixture or one-off
      verification script) that needs the digital_twins/hypotheses/audit_log tables to already
      exist, so this finally closes a gap every earlier phase's tests/scripts had to work around
      individually
- [x] `src/digital_twin/retrieval.py` -- added `list_patient_ids()` (distinct patient_ids with a
      stored twin); `src/fusion_layer/retrieval.py` -- added `get_hypotheses_for_patient()`,
      matching by parsing each `source_embedding_ids` entry's leading `"{patient_id}:..."`
      component (there's no `patient_id` column on `Hypothesis` since one hypothesis can span
      several patients) rather than a database-level JSON query, portable across SQLite/Postgres
- [x] `app/main.py` -- Streamlit UI: a patient picker (populated from `/patients`, not
      hardcoded); a "Digital Twin" tab with nested tabs ("All domains"/"EMR only"/"Genomic
      only"/"Wearable only") rendering each domain's embedding as a line chart labeled with its
      pipeline_version; a "Hypotheses" tab listing every hypothesis for the selected patient with
      its supporting evidence and a `source_embedding_ids` traceability block. Talks to the API
      over HTTP (`requests`, `API_BASE_URL` env var, defaults to `http://localhost:8000`) rather
      than importing `src/` or querying the database directly, so the UI only ever sees what the
      API actually serves -- the same contract any other API client would have
- [x] `docker-compose.yml` -- added a `streamlit` service (same image as the existing `app`
      service, built from the same `docker/Dockerfile`, just a different `command:` override --
      no second Dockerfile needed) on port 8501, reaching the API over the compose network at
      `http://app:8000` (Docker's internal DNS resolves the service name). Kept the existing `app`
      service's name as-is rather than renaming it to `api` -- avoided unnecessary churn against
      already-documented commands (`docker compose run --rm app pytest`, used throughout
      PROGRESS.md and README.md) for a purely cosmetic rename
- [x] `tests/test_api.py` (13 tests) -- against an isolated in-memory SQLite database
      (`StaticPool` + `check_same_thread=False`, needed because `TestClient` dispatches route
      handlers on a worker thread, not the test's own thread -- a bare in-memory SQLite
      connection is both thread-bound and, per connection, its own separate empty database)
      wired in via FastAPI's `dependency_overrides`: every endpoint returns 200 with
      correctly-shaped data against a twin whose three domains carry distinct,
      individually-recognizable embeddings; each domain endpoint's response never contains
      another domain's key, embedding, or pipeline_version (checked positively -- the returned
      values are compared against the *other* domains' actual seeded values, not just "some
      value present"); 404s for an unknown patient; hypotheses endpoint returns the seeded
      hypothesis with its `source_embedding_ids` intact, and 200 + empty list (not 404) for a
      patient with none yet
- [x] Verified end-to-end for real, not just via pytest: built and ran both Docker services
      (`docker compose up -d`), confirmed `/health` and `/patients` respond correctly from the
      host and the Streamlit UI at `localhost:8501` is reachable, then drove the actual UI in a
      browser -- selected different patients, confirmed each domain-only tab shows only that
      domain's chart, confirmed the Hypotheses tab shows patient-1/2/4's real Phase 5 hypothesis
      (9 source_embedding_ids) when patient-1 is selected and patient-3/5's different hypothesis
      (6 source_embedding_ids, correctly *not* patient-1's) when patient-3 is selected. No
      console errors. Stopped both containers afterward (`docker compose down`)

**Phase 8 -- Final Review**
- [x] Ran the full pytest suite (all nine test files, covering all seven working phases) in both
      local venv and Docker. All 87 tests passed in both -- no failures found, so there was
      nothing to fix
- [x] Rewrote `README.md` end to end as the project's front door: what this project is, an
      architecture overview table, a `docker compose up --build` quick start with the exact URLs
      for the API and the Streamlit UI, consolidated data-placement instructions (what's
      committed vs. what needs to be downloaded/generated and where it goes), local (non-Docker)
      setup, the API reference, and the test-running instructions -- reorganizing and tightening
      material that had accreted phase-by-phase rather than dropping any of the operational
      detail those phases established
- [x] Added a "Migrating to PostgreSQL later" section to the README: uncomment the `postgres`
      service block in `docker-compose.yml`, set `DATABASE_URL` in `.env` to a PostgreSQL
      connection string, `docker compose up --build` -- no code changes, since `src/db/session.py`
      already builds its engine from whatever `DATABASE_URL` it finds and every model uses
      portable SQLAlchemy column types
- [x] Added a phase-completion overview table at the top of this file (all 8 phases, all
      Complete) -- the detailed per-phase logs below are unchanged, this is a quick-glance summary
      on top of them, not a replacement

**Phase 9 -- Clinical-language hypotheses (post-review refinement)**: the Hypotheses tab was
generating claims from raw embedding statistics (L2 norm, mean, std) instead of the clinical facts
those embeddings represent. Architecture doc Section 4.2's own example hypothesis reads
"a subgroup characterized by specific autonomic activation patterns, poor response to a class of
analgesics, and enrichment in particular inflammatory pathways" -- clinical language, not vector
math. Exposed each Layer 1 pipeline's already-extracted labeled data and threaded it through
Layer 2 storage into Layer 3's prompt, the API, and the UI
- [x] `src/emr_pipeline/summary.py` (new) -- `summarize_clinical_events()`: groups the Stage 3/4
      timeline's `ClinicalEvent`s into `{"diagnoses", "medications", "symptoms"}`, deduped
      case-insensitively. Diagnosis/medication events only count when `source == "structured"`
      (straight FHIR text) -- note-derived matches use a "first word over 4 characters" heuristic
      that occasionally produces a generic non-clinical word (e.g. "index" out of "Body mass index
      30+ - obesity (finding)", "history" out of "history of coronary artery bypass grafting"),
      harmless diluted into a 768-dim embedding mean-pool but wrong to surface as a diagnosis in a
      human/LLM-facing summary. Symptom matches are exempt (`SYMPTOM_LEXICON` is a small, always-
      clean curated vocabulary, not derived via that heuristic). Deliberately excludes lab events
      entirely: `Observation` text bakes in the specific measured value per draw, so distinct lab
      text doesn't compress into a short label list the way diagnosis/medication names do -- a
      patient with routine labs produced 190+ near-duplicate entries under any naive approach.
      `run_emr_pipeline_for_patient()`'s returned dict gained a `"clinical_summary"` key
- [x] `src/genomics_pipeline/summary.py` (new) -- `summarize_pathway_profile()`: labels the
      `GenomicPathwayProfile.embedding`'s pathway dimensions by their own `pathway_names` into
      `{"pathway_scores": {name: score}, "ancestry_pcs": [...]}` -- the same values, just named
      instead of left as anonymous vector positions
- [x] `src/wearable_pipeline/summary.py` (new) -- `summarize_wearable_profile()`: the actual mean/
      max activation score across a patient's windows plus a plain-language interpretation ("low"/
      "moderate"/"high autonomic/stress activation") against fixed thresholds -- explicitly not a
      validated severity scale, same caveat as the "ouch meter" itself (Phase 2 Known Issues)
- [x] `src/digital_twin/models.py` -- `DigitalTwin` gained `emr_summary`/`genomic_summary`/
      `wearable_summary` JSON columns (nullable, for any pre-existing row; every twin assembled
      going forward always has one -- `assembly.py` requires all three as arguments, not optional).
      `src/digital_twin/assembly.py`/`orchestrate.py`/`retrieval.py` updated to require, compute,
      and return them alongside each domain's embedding
- [x] `src/fusion_layer/formatting.py` -- rewrote `format_patient_summary()`/
      `format_cluster_summary()` to build prompt text from each domain's labeled summary instead
      of embedding statistics: EMR lines list diagnoses/medications/symptoms; genomic lines list
      elevated pathway names with scores; wearable lines state the activation interpretation. The
      cluster-level aggregate (previously a mean-L2-norm-across-cluster stat) now reports what's
      actually *shared* across every member per domain (set intersection of diagnoses/medications/
      symptoms and of elevated pathway names, plus the range of wearable activation scores) --
      matching what a "subgroup characterized by..." hypothesis needs to point to
- [x] `src/fusion_layer/reasoning.py` -- updated `_SYSTEM_PROMPT`/`_build_prompt()` to describe the
      input as a clinical/genomic/wearable summary (not "embedding statistics") and explicitly
      instruct clinical language over vector statistics, with the architecture doc's own example
      phrasing folded into the prompt
- [x] `api/schemas.py`/`api/main.py` -- `DomainEmbedding`/`DomainResponse` gained a `summary: dict`
      field, populated from the twin's new summary columns (defaulting to `{}` for the nullable-
      column edge case)
- [x] `app/main.py` -- the Digital Twin tab now shows each domain's plain-language summary
      (diagnoses/medications/symptoms; elevated pathways; activation interpretation) as the primary
      view, with the raw embedding vector/line chart moved into a collapsed "Technical detail (raw
      embedding vector)" expander per domain
- [x] Migrated the real `data/processed/twin.db`: this project has no migration tool (no Alembic),
      and `Base.metadata.create_all()` only creates missing tables, it doesn't `ALTER` existing
      ones -- so the pre-existing `digital_twins` table needed the new columns added some other
      way. Dropped and recreated `digital_twins`/`hypotheses` (the existing 5 twins/2 hypotheses
      were already documented as an arbitrary-ID-mapping mechanism demonstration, not real
      clinical data -- see Known Issues -- so nothing of substance was lost) and re-ran
      `orchestrate_twins_for_cohort()` with the same positional ID mapping used since Phase 4
- [x] Re-ran hypothesis generation for the full cohort. Hit two real, one-off Claude tool-call
      formatting misses along the way -- once `supporting_evidence` came back as a single string
      instead of an array, once `source_embedding_ids` was missing entirely -- both correctly
      rejected by the existing strict schema validation (nothing invalid was ever stored) and both
      succeeded on a plain retry, confirming these were non-deterministic model-output variance,
      not a problem with the new prompt content. Final result, both hypotheses stored in the real
      database: "Psychosocial-stress-associated subgroup with chronic pain/inflammatory
      comorbidity and moderate autonomic activation, absent a unifying genomic pathway signal"
      (patient-1/2/4) and "Reproductive-age women on combined oral contraceptive ... therapy with
      concurrent psychosocial stress, oral health disease burden, and pain symptomatology, but
      without corresponding elevation in autonomic/stress activation or genomic pathway signal"
      (patient-3/5) -- confirmed zero vector-math markers (`L2_norm`, `mean=`, `std=`, `dim=`) in
      either, by direct string search
- [x] Verified end-to-end for real, not just via pytest: rebuilt both Docker services, confirmed
      `/patient/{id}/hypotheses` returns the new clinical-language content over HTTP, then drove
      the actual Streamlit UI in a browser -- the EMR/Genomic/Wearable panels show plain-language
      summaries by default with the raw vector chart correctly tucked into a collapsed expander,
      and the Hypotheses tab renders the new clinically-worded hypothesis with no vector-math
      language visible anywhere. Stopped both containers afterward
- [x] `tests/test_emr_pipeline.py`/`test_genomics_pipeline.py`/`test_wearable_pipeline.py` --
      added unit tests for each new `summarize_*()` function (grouping/dedup/structured-only
      filtering for EMR; name-to-score labeling for genomics; mean/max/interpretation-threshold
      correctness for wearable), plus an end-to-end assertion that real pipeline output actually
      includes a non-trivial labeled summary
- [x] `tests/test_fusion_layer.py` -- rewrote the formatting tests to assert real clinical terms
      (medication/diagnosis/pathway names, activation interpretation) appear in the formatted text
      and that vector-math markers (`L2_norm`, `mean=`, `std=`, `dim=`) never do; added a test that
      inspects the actual mocked `client.messages.create` call arguments to confirm the labeled
      clinical summary -- not vector statistics -- is what's really sent to the LLM
- [x] Updated every other call site broken by `assemble_and_store_twin()`'s three new required
      parameters (`tests/test_digital_twin.py`, `tests/test_digital_twin_orchestrate.py`,
      `tests/test_governance.py`, `tests/test_api.py`) to supply them, and strengthened several of
      those tests' assertions to also cover the new summary fields rather than just adding
      placeholder values to keep them passing

**Phase 10 -- Deployment: bake in the pre-populated demo database**: so the demo has real data to
show immediately on a host with no persistent volume mounted (e.g. a plain `docker run`, or a
hosting platform that doesn't attach one), rather than coming up empty until someone re-runs the
Phase 1-5 pipelines by hand
- [x] `.dockerignore` previously excluded `data/processed/*.db` unconditionally -- that's why
      `data/processed/twin.db` was never in the image before, not anything about the Dockerfile's
      `COPY . .` itself. Added a scoped `!data/processed/twin.db` negation so just that one file
      (5 patients, their digital twins, and both fusion-layer hypotheses -- 192KB) makes it into
      the build context; `data/raw/`, `chroma_db/`, and any other `data/processed/*.db` file stay
      excluded
- [x] `docker/Dockerfile` -- no new `COPY` step needed; the existing `COPY . .` already picks up
      `twin.db` once `.dockerignore` allows it through. Added a comment there explaining why the
      image now contains a database file and clarifying that `docker-compose.yml`'s
      `./data:/app/data` volume mount still takes precedence for local dev -- the baked-in copy is
      what a plain `docker run` (no volume) falls back to, not something that overrides local runs
- [x] Verified the built image actually contains the *populated* database, not an empty one, three
      ways: (1) `docker run --rm <image> ls -la /app/data/processed/twin.db` -- present, 196608
      bytes, matching the host file's size exactly; (2) ran a Python one-liner inside a fresh
      container (still no volume) querying the DB directly -- 5 twins (`patient-1`..`patient-5`),
      2 hypotheses; (3) started the actual API server in a container with **no volume mount at
      all** (`docker run -p 8010:8000 <image>`, deliberately not `docker compose up`, so nothing
      could be masking an empty baked-in DB with host data) and confirmed `GET /patients` and
      `GET /patient/patient-1/hypotheses` return the same real patients and the same
      clinically-worded Phase 9 hypothesis over HTTP
- [x] Confirmed `docker compose up` (with its volume mount) still works unchanged -- the host's
      live `data/processed/twin.db` still takes precedence there, exactly as before; the two
      behaviors (baked-in fallback vs. volume-mounted local persistence) coexist without conflict
- [x] Confirmed `data/processed/twin.db` remains gitignored (`.gitignore` is untouched -- only
      `.dockerignore`, a separate mechanism, changed) -- this change affects what goes into Docker
      image layers, not what git tracks

**Phase 11 -- Deployment: Render Blueprint (`render.yaml`)**: two web services from this repo --
the FastAPI backend and the Streamlit UI -- both built from the existing `docker/Dockerfile`,
mirroring `docker-compose.yml`'s local two-service setup but for Render's hosted platform
- [x] `render.yaml` (new, project root) -- `digital-twin-api` and `digital-twin-streamlit`, both
      `runtime: docker`, `dockerfilePath: ./docker/Dockerfile`, `dockerContext: .` (same image
      both services build from, just like the two docker-compose.yml services). Verified the
      current Render Blueprint YAML schema directly against Render's docs before writing this
      (their spec has changed over time -- e.g. `runtime` replacing a deprecated `env` field)
      rather than trust unverified memory of it
- [x] Each service's `dockerCommand` overrides the Dockerfile's default `CMD` with the same
      per-service start command `docker-compose.yml` uses (`uvicorn api.main:app`/
      `streamlit run app/main.py`), except binding to Render's injected `$PORT` instead of the
      hardcoded 8000/8501 docker-compose.yml uses -- confirmed via Render's docs that a web
      service must listen on whatever `$PORT` it's given (default 10000), not a fixed port
- [x] `healthCheckPath: /health` (API, already existed) / `/_stcore/health` (Streamlit's own
      built-in liveness endpoint, confirmed via Render/Streamlit docs rather than assumed)
- [x] The Streamlit service reaches the API over Render's private network via `API_BASE_URL`,
      set through `fromService: {name: digital-twin-api, property: hostport}` -- Render's
      mechanism for injecting one service's internal `host:port` into another's environment,
      not `localhost` and not a value invented/hardcoded here
- [x] Found and fixed a real interoperability gap while verifying this: Render's `hostport`
      property returns a bare `host:port` with no URL scheme (confirmed via Render community
      docs/examples), but `app/main.py`'s `API_BASE_URL` was only ever exercised locally as a
      full URL (`http://app:8000` from docker-compose.yml, or its own `http://localhost:8000`
      default) -- unchanged, the app would have built a malformed URL like
      `digital-twin-api-xyz:10000/patients` (no scheme) against Render's value and every
      request would fail. Added `_resolve_api_base_url()`, which prepends `http://` only when
      the env var doesn't already start with `http://`/`https://` -- backward-compatible with
      both existing conventions (bare local default, full docker-compose.yml URL), and now also
      correct for Render's bare-hostport convention
- [x] Verified the fix for real, not just by reasoning about it: ran the actual Streamlit app
      locally with `API_BASE_URL="localhost:8000"` (bare, no scheme -- the exact shape Render's
      `hostport` produces) against a real running API container, and confirmed in a browser that
      it resolves the URL correctly and renders real patient/hypothesis data, not an error
- [x] No `plan`/`region` specified for either service -- left for Render's own defaults /
      dashboard configuration rather than guessing at a pricing tier the user didn't ask for
- [x] Deliberately did not add a Render Postgres resource, a persistent disk, or an
      `ANTHROPIC_API_KEY` env var -- none of those were part of what was asked (two services
      matching docker-compose.yml's existing wiring), and `docker-compose.yml` itself doesn't
      pass `ANTHROPIC_API_KEY` to either service today (the API's endpoints are all read-only,
      no live Claude calls at request time) or configure persistent storage beyond its local bind
      mount, which doesn't have a Render equivalent in scope here. `DATABASE_URL` is included
      (optional, `sync: false`) only because docker-compose.yml's `app` service already exposes
      that exact same hook

**Phase 12 -- Adopt Alembic for schema migrations**: closes the Known Issues item that's bitten
this project once already -- Phase 9 had to drop and recreate `digital_twins`/`hypotheses` by
hand because `Base.metadata.create_all()` can only ever add a missing table, never `ALTER` an
existing one. First of the user's five requested fixes, done first per the agreed phase order
(Alembic unblocks the rest cleanly, since missing-data detection and the identity-mapping table
both want new columns/tables)
- [x] Added `alembic` to `requirements.txt`; ran `alembic init migrations` -- a top-level
      `migrations/` directory (not the default `alembic/`, to match this project's plain-English
      top-level directory naming) plus `alembic.ini` at the project root
- [x] `migrations/env.py` rewritten so Alembic shares the project's single source of truth for
      both *what* the schema should be and *where* the database is, rather than introducing a
      second, divergence-prone copy of either:
      - `target_metadata = Base.metadata` (`src/db/base.py`), with `src.digital_twin.models`/
        `src.fusion_layer.models`/`src.governance.models` imported solely for the side effect of
        registering their tables -- autogenerate (and a from-scratch `upgrade head`) only sees a
        table whose model module has actually been imported here
      - URL resolution: `config.get_main_option("sqlalchemy.url") or DATABASE_URL` (imported
        from `src.db.session`) -- the normal CLI path (`alembic upgrade head`, no override) reads
        whatever `DATABASE_URL` the shell environment resolves to, identically to how the app
        itself connects, with zero extra config; a Python-driven caller (tests; see below) can
        still override the target database explicitly via `Config.set_main_option(...)` without
        touching process environment variables. Deliberately does *not* import `src.db.session`'s
        already-built `engine` singleton -- Alembic always manages its own connection; matching
        URLs is what actually needs to be consistent, not object identity
      - `render_as_batch=True` when the dialect is `sqlite` -- the actual mechanism that fixes
        the Phase 9 problem. SQLite can't `ALTER TABLE` to add/drop a column or change a
        constraint directly; batch mode works around this by rebuilding the table under the hood
        (copy to a temp table with the new schema, copy the rows, swap) instead of needing a
        manual drop-and-recreate. Gated on dialect since Postgres doesn't need (and doesn't want)
        this workaround
      - `alembic.ini`'s placeholder `sqlalchemy.url` left blank rather than hardcoded, since
        `env.py` ignores it unless something has explicitly set it
- [x] Generated the baseline revision (`migrations/versions/30894153b2bf_...py`) via
      `alembic revision --autogenerate` run against a brand-new, empty throwaway SQLite file
      (not the real database) -- guarantees the generated migration is a clean "create everything
      from scratch" script reflecting exactly the current 3 tables' columns/types/nullability/
      constraints/indexes, not a diff against whatever state the real database happened to be in.
      Inspected the generated file by hand before trusting it; matches `DigitalTwin`/`Hypothesis`/
      `AuditLogEntry` column-for-column, including `digital_twins`' `UniqueConstraint` and both
      tables' `patient_id` index
- [x] Verified, methodically, before touching the real database (per the user's explicit "test on
      a copy first"):
      1. `alembic upgrade head` against a fresh empty file creates all 3 tables + `alembic_version`,
         schema matching the models exactly
      2. `alembic stamp head` against a byte-for-byte copy of the real, populated
         `data/processed/twin.db` changes nothing except adding the `alembic_version` bookkeeping
         table -- row counts (5 digital_twins, 2 hypotheses, 376 audit_log) and actual content
         (hypothesis text, embedding lengths) identical before/after, confirmed by direct query,
         not just "no error was raised"
      3. The actual point of adopting this: added a throwaway test migration that adds a column
         to `digital_twins` via `batch_alter_table`, ran `alembic upgrade head` against the
         stamped copy, confirmed the column appears *and* all 5 rows' data survives intact --
         this is the exact operation Phase 9 couldn't do and had to work around by hand. Deleted
         the throwaway migration file (and its `__pycache__` artifact) afterward; it was never
         applied to the real database and never entered the committed migration history
      4. Backed up the real `data/processed/twin.db` (MD5-verified identical to the copy already
         tested) before running `alembic stamp head` against it for real -- row counts and content
         confirmed identical afterward, `alembic_version` now present at the baseline revision
- [x] `src/db/migrate.py` (new) -- `run_migrations_to_head()`, a thin programmatic wrapper
      (`alembic.command.upgrade(cfg, "head")` with an absolute `script_location`, robust to
      whatever the calling process's working directory is) around the exact same operation the
      CLI performs. `api/main.py`'s `lifespan` now calls this instead of
      `Base.metadata.create_all(bind=engine)` -- a deliberate, flagged behavior change: a
      brand-new database still gets its schema created automatically on first app startup (zero
      new manual setup step, preserving this project's existing "it just works" ergonomics), but
      it now happens via a real migration rather than `create_all`'s "add missing tables only,
      never alter" limitation. Safe to call against a database already at `head` (e.g. the
      demo database baked into the Docker image, already stamped there) -- a no-op, same as
      `alembic upgrade head` would be from the CLI
- [x] `tests/test_migrations.py` (new, 6 tests) -- all against throwaway `tmp_path` SQLite files,
      never the real database: `target_metadata` actually includes all 3 known tables (guards
      against a future model file existing but never being imported in `env.py`, which would make
      autogenerate silently blind to it); a fresh `upgrade head` creates every table, with exactly
      the columns/nullability `Base.metadata` expects for `digital_twins` specifically (the table
      that mattered most in Phase 9); `upgrade head` is idempotent (running it twice doesn't
      error or duplicate anything); `stamp head` against a database populated the
      `Base.metadata.create_all()` way (simulating "a pre-Alembic populated database") never
      touches the row it finds there; `run_migrations_to_head()` (the function the API's lifespan
      calls) honors `DATABASE_URL` -- this last one runs in a genuine subprocess rather than
      reloading `src.db.session` in-process, specifically because an in-process reload would risk
      leaving the test session's shared `src.db.session` module pointed at a throwaway path for
      every test that runs afterward (`monkeypatch`'s own env var revert happens *after* the test
      function returns, too late for an in-test reload to undo cleanly) -- caught and fixed before
      this ever became a real flaky-test-suite risk, not after
- [x] Verified end-to-end in Docker, not just locally: rebuilt the image (now bakes in the
      already-stamped database, since stamping the real file before building means the baked-in
      copy carries `alembic_version` along automatically -- no extra Docker step needed); ran the
      container with the baked-in database (already at head -- confirmed `/patients`/`/hypotheses`
      serve the real 5 patients and both hypotheses unchanged); ran it again with `DATABASE_URL`
      pointed at a location with no database file at all (confirmed a real migration runs --
      `Running upgrade -> 30894153b2bf` in the logs, not silence -- and creates the schema
      correctly); confirmed `docker compose up`'s normal volume-mounted local-dev flow is
      unaffected
- [x] README.md -- new "Schema migrations (Alembic)" subsection: how startup now works, how to
      add a future schema change (`alembic revision --autogenerate` then restart the app, or
      `alembic upgrade head` directly), and the one-time `alembic stamp head` step documented for
      anyone with their own pre-Alembic local database (not the project's own committed baseline,
      which is already stamped)

**Phase 13 -- Query/trace layer**: first of the user's five requested fixes after Alembic
(phase order: Alembic, then query/trace layer, then missing-data, then identity mapping, then
real genomics, then run-from-the-app). Authentication stays explicitly out of scope throughout
(documented limitation, no API keys added). Closes two gaps the project had carried since Phase
6/7: no read access to the audit log at all, and every stored timestamp displayed as a raw
exact UTC value rather than the Safe-Harbor-style relative-time display agreed with the user
- [x] `src/governance/time_display.py` (new) -- `relative_time()`: "2 months ago"/"in 3 hours"/
      "just now" style strings, computed fresh on every call, never persisted -- the exact UTC
      timestamp stays available wherever it's already stored, for genuine audit/traceability use;
      only the person-facing *display* defaults to the relative form. `to_utc_aware()` fixes a
      real round-trip gap confirmed by direct query: SQLite drops the `tzinfo` marker on read even
      though every write path in this project already uses `datetime.now(timezone.utc)` -- without
      re-attaching UTC at the display boundary, naive-vs-aware datetime subtraction would raise
- [x] `src/governance/retrieval.py` (new) -- `get_audit_log_entries()`/
      `get_audit_log_entries_for_stage()`: the audit log had a writer (`log_audit_event`, Phase 6)
      but no reader at all before this phase. Deliberately twin-agnostic (works off a raw
      `patient_id` string, not a `DigitalTwin`) to avoid a real circular import:
      `src.digital_twin.assembly` already imports `src.governance.audit`, so `src.governance`
      importing `src.digital_twin` back would create a cycle -- the twin-aware merging logic lives
      in `api/main.py` instead, which already depends on both packages
- [x] Found and fixed a real structural gap while wiring the trace endpoint below:
      `GET /patient/{id}/trace/{domain}` initially returned zero audit rows for every domain.
      Root cause -- not a bug in the new code, but the disjoint-ID-space limitation this project
      has documented since Phase 4 made concrete: the EMR/wearable/genomics pipelines log their
      own audit rows under their own raw source ID (a Synthea UUID, "S1", a VCF sample ID), never
      under a digital twin's unified `patient_id`, because `DigitalTwin` never recorded which
      source ID produced each domain. Fixed by adding `emr_source_id`/`genomic_source_id`/
      `wearable_source_id` (nullable `String`) to `DigitalTwin`, threading them through
      `assemble_and_store_twin()`/`orchestrate_twin_for_patient()`, and generating+applying an
      Alembic migration for the real database (tested on a copy first, per Phase 12's established
      discipline) -- `migrations/versions/83701f09942d_...py`. This is narrower than the full
      identity-mapping table the user asked for next (a twin-assembly-time provenance pointer, not
      a cohort-level identity-matching decision table) and doesn't replace that upcoming work
- [x] `src/digital_twin/retrieval.py` -- `get_twin_domain()`'s returned dict gained `source_id`;
      added `search_twins()`, a deliberately narrow whitelist of (domain, field) combinations
      (`SEARCHABLE_STRING_LIST_FIELDS`/`SEARCHABLE_STRING_SCALAR_FIELDS`/
      `SEARCHABLE_NUMERIC_SCALAR_FIELDS`/`SEARCHABLE_KEYED_NUMERIC_FIELDS`) rather than a generic
      query language over the `*_summary` JSON blobs -- every searchable field is one this
      project's own `summary.py` modules already produce, so searching never opens a new data path
      or surfaces anything not already reachable through `get_twin_domain()`. Raises `ValueError`
      (surfaced as a 400 by the API) for an unrecognized (domain, field) pair, a query with no
      operator at all, or an operator that doesn't fit the field's type
- [x] `src/fusion_layer/formatting.py` -- `parse_embedding_id()`, the inverse of `embedding_id()`;
      returns `None` (never raises) for anything that doesn't parse cleanly, since a citation-
      resolution caller treats a malformed reference the same as "doesn't resolve"
- [x] `src/fusion_layer/retrieval.py` -- `get_hypothesis_by_id()`/`get_hypothesis_sources()`: makes
      the "traceability layer" guarantee (architecture doc Section 5 -- every hypothesis's
      `source_embedding_ids` is checked against its real candidate list before storage) directly
      queryable instead of leaving a caller to decode opaque `"patient-1:v1:emr"`-style strings
      itself. Returns `{"hypothesis", "resolved": [...], "unresolved": [...]}`; `unresolved`
      should always be empty for any hypothesis this system actually generated
- [x] `api/schemas.py`/`api/main.py` -- four new read-only endpoints, all behind the same
      no-authentication posture as every existing endpoint (documented limitation, unchanged by
      this phase): `GET /patient/{id}/audit-log` (merges rows logged under the twin's own
      `patient_id` with, per domain, that domain's own pipeline-run rows looked up via its
      recorded `source_id`; empty list, not 404, for a patient with no history); `GET
      /patient/{id}/trace/{domain}` (one domain's summary+embedding_id+pipeline_version+source_id
      joined with that domain's own audit rows; 400 for an unknown domain, 404 for an unknown
      patient, empty `audit_log` -- not an error -- when `source_id` is `None`); `GET
      /hypothesis/{id}/sources` (resolves `source_embedding_ids` into real domain data; 404 for an
      unknown hypothesis id); `GET /patients/search` (thin wrapper over `search_twins()`, a
      `ValueError` becomes a 400 with the underlying message). Every new timestamp field is paired
      with its own `*_relative` string (`FullTwinResponse`/`HypothesisResponse` gained
      `created_at_relative`; the new `AuditLogEntryResponse` carries `timestamp_relative`)
- [x] `app/main.py` -- two new top-level tabs ("Audit Log": every audit row for the selected
      patient in a table, most recent first; "Search": a form built from the same whitelist
      `search_twins()` enforces, not a free-text query box) plus two existing views reworked: each
      digital-twin domain panel gained a "Provenance" expander showing its `source_id` (with the
      demo-convention caveat restated inline) and that domain's own trace audit rows; the
      Hypotheses tab's opaque `source_embedding_ids` code block was replaced with
      `/hypothesis/{id}/sources`-resolved, human-readable source entries (with an explicit warning
      block for the `unresolved` case, which should never actually trigger)
- [x] `tests/test_governance.py`/`test_fusion_layer.py`/`test_digital_twin.py`/`test_api.py` --
      added tests for every new function and endpoint above: `time_display.py`'s unit-boundary
      behavior and naive/future-timestamp handling; `governance/retrieval.py`'s per-patient and
      per-stage filtering; `parse_embedding_id()`'s round-trip and malformed-input cases;
      `get_hypothesis_sources()`'s resolved/unresolved paths; `search_twins()` across every
      whitelisted field kind plus every error path (unknown field, missing operator, wrong
      operator for the field's type, missing `key` for `pathway_scores`, latest-version-only); all
      four new endpoints' 200/400/404 behavior, including that an unknown patient's audit log is a
      200+empty list (not a 404) and that a twin assembled without a `source_id` still traces
      cleanly with an empty `audit_log`
- [x] Verified the UI changes without a connected browser extension this session: ran the API and
      Streamlit app locally, confirmed the 4 new endpoints return correct real data via `curl`
      against the project's actual 5-patient database, then drove `app/main.py` headlessly through
      Streamlit's own `AppTest` framework (executes the real script in-process against the live
      local API) -- confirmed no exceptions on initial render, the Audit Log tab's dataframe
      renders 119 real rows for patient-1, the Search tab's widgets (domain/field selectors, a
      "Contains"/"Pathway name"/min-max set that changes with the selected field) exist and a real
      button-click search for `emr`/`diagnoses` contains `"Fibromyalgia"` correctly returns only
      patient-1, a genomic keyed-number search against the real (all-`-0.0`) `Drug metabolism`
      pathway correctly returns no matches, and the empty-query case shows the "Enter at least one
      search condition" warning rather than erroring
- [x] Verified end-to-end in Docker across the established 3-scenario convention (schema-affecting
      change, since this phase added the `source_id` migration): baked-in DB with no volume mount
      (`/trace/emr` correctly returns `source_id` and 40 real audit rows); `docker compose up`'s
      volume-mounted DB (`/patients/search` and `/hypothesis/1/sources` both correct against the
      live host database); a genuinely fresh `DATABASE_URL` with no existing file (confirmed both
      migrations run in order from the log output -- `-> 30894153b2bf` baseline, then
      `30894153b2bf -> 83701f09942d` source_id columns -- not just the baseline alone)
- [x] Asked (after reporting this phase complete) to confirm two specific guarantees before
      moving on, which surfaced two real gaps -- both fixed in this phase, not deferred:
      1. **A real, previously-undetected PHI leak, caught by a new end-to-end test.** Added
         `tests/test_api.py::test_api_responses_never_leak_a_raw_patient_identifier_end_to_end`
         (runs against the REAL `data/processed/twin.db` via a bare `TestClient(app)` with no
         dependency override -- the exact wiring any other HTTP client of the running API has,
         not the isolated per-test fixture every other test in that file uses -- and checks every
         response from every new endpoint against each real patient's actual raw identifiers).
         It immediately failed: `GET /patient/{id}/audit-log`'s `source_file` field returns
         Synthea's own EMR bundle filename verbatim, and Synthea names those files
         `"{given}_{family}_{patientId}.json"` (e.g.
         `"Del587_Abernathy524_d98c0bff-....json"`) -- a real given+family name embedded directly
         in a path string, despite every *structured* demographic field already being
         de-identified upstream since Phase 1. This column has faithfully recorded that real path
         since Phase 6; nothing read it back out through the running application until this
         phase's audit-log/trace endpoints did, so the leak existed in the data the whole time but
         had no way to reach a client before now. Fixed with a new, narrowly-scoped
         `src/governance/redact.py` (`redact_source_file()`): if a `source_file`'s basename
         contains a UUID, keeps only the UUID onward (the same value this project already
         intentionally serves elsewhere as `source_id`), stripping whatever name-bearing prefix
         preceded it; any other value (genomics'/wearable's own filenames, which don't embed a
         real name) passes through unchanged. Applied at `api/main.py`'s `_audit_entries()` --
         the one place both `/audit-log` and `/trace/{domain}` build their response rows from --
         rather than changing what `log_audit_event()` actually writes, since the real,
         already-logged audit history shouldn't be rewritten and no other phase's pipeline logic
         needed to change. The new end-to-end test, plus 5 new direct unit tests for
         `redact_source_file()` in `tests/test_governance.py`, now pass; confirmed live against
         the real running API too (`/trace/emr`'s `source_file` is now
         `"data/raw/emr/d98c0bff-....json"`, no name). One deliberate, documented carve-out in the
         new test itself: each patient's own raw Synthea `Patient.id` UUID is excluded from that
         patient's deny-list, since `DigitalTwin.emr_source_id` intentionally stores and
         `/trace/emr` intentionally serves that exact value as a provenance pointer -- a
         deliberate design choice (demo-convention pairing, not a real identity claim), distinct
         from the real PHI categories (name/phone/SSN/driver's license/passport/address/DOB) the
         test otherwise enforces strictly, including across patients.
      2. **A real cross-patient data leak in the UI, introduced by this very phase.** Before this
         phase, the Hypotheses tab showed a hypothesis's `source_embedding_ids` as opaque
         `"patient-2:v1:emr"`-style strings (Phase 7) -- unreadable, but not a content leak. This
         phase's resolved "Sources" view (replacing that opaque block) rendered every cited
         patient's *full clinical summary*, so viewing patient-1's page could show patient-2's or
         patient-4's actual diagnoses/medications, because a cluster-level hypothesis
         legitimately cites multiple cohort members' embeddings (architecture doc Section 4.2 --
         a hypothesis describes a subgroup, not one person) and `/hypothesis/{id}/sources`
         correctly resolves all of them, by design, for traceability. Fixed in `app/main.py`:
         `_render_hypothesis_sources()` now takes the currently-selected `patient_id` and shows
         full summary content only for sources belonging to that patient; every other cited
         patient still gets its identifying citation line (patient_id/domain/twin version -- the
         actual traceability reference), just never its structured clinical content. New
         `tests/test_app_ui.py` (new file -- `app/main.py` had no test coverage at all before
         this, per Phase 11's own Known Issues note) runs the real script headlessly via
         Streamlit's `AppTest` framework against a monkeypatched `requests.get` (so it's fast and
         deterministic, independent of a live server/database) with a deliberately-crafted
         two-patient/one-shared-hypothesis scenario; confirmed the test actually catches the
         regression by re-running it against the pre-fix code first (fails as expected), then
         confirmed it passes with the fix. The Search tab's cross-cohort results are a
         deliberate, separately-labeled exception to "one patient's data at a time" (it's
         explicitly a cohort-wide search tool, documented as such in its own caption), not
         something this fix touches.

**Phase 14 -- Missing-data detection**: second of the user's five requested fixes (phase order:
Alembic, query/trace layer, missing-data -- done -- then identity mapping, then real genomics,
then run-from-the-app). Per the user's spec: detection and flagging per pipeline; `imputed` is
always `False` (flag only, never fill in a value); kept out of the Claude prompt; plus a
gap-injection demo on simulated copies (never the real 5-patient data), displayed with a
clearly-labeled "SIMULATED GAPS - demo only" marker
- [x] `src/{emr,genomics,wearable}_pipeline/missing_data.py` (new, one per pipeline, same
      per-pipeline convention as Phase 9's `summary.py` modules) -- each returns
      `{"missing": [...], "flagged": bool, "imputed": False}`:
      - EMR's `detect_missing_emr_data()`: no diagnosis/medication/symptom events extracted at
        all, or no free-text clinical notes found.
      - Wearable's `detect_missing_wearable_data()`: an entire expected session (Final/
        Midterm 1/Midterm 2) missing for a subject, no event windows produced at all, or (per
        session actually present) no tagged button-press events found -- already a documented,
        expected condition for most "Final" sessions since Phase 2, now an explicit per-patient
        flag instead of only general project-level prose.
      - Genomics' `detect_missing_genomics_data()`: one or more missing (`NaN`) genotype calls
        for a sample, counted against the variant table's total -- `vcf_loader.py` already
        represents a missing call as `NaN` (its own docstring), this module only counts and
        reports that, never fills one in.
- [x] Wired into each pipeline's own `run_*_pipeline()` right where Phase 9's `summarize_*()` is
      called: EMR's returned dict gained a `"missing_data"` key; `WearableProfile`/
      `GenomicPathwayProfile` each gained a `missing_data: dict` field (defaulted to `{}`,
      populated after construction -- detection needs each pipeline's own raw inputs, not just
      the finished profile object, so it can't live inside `embedding.py`'s profile builders).
- [x] `src/digital_twin/models.py` -- `DigitalTwin` gained `emr_missing_data`/
      `genomic_missing_data`/`wearable_missing_data` (nullable JSON), deliberately separate
      columns from `*_summary`, never read by `src/fusion_layer/formatting.py` (which only ever
      reads `*_summary`) -- the "kept out of the Claude prompt" requirement enforced by
      construction, not just convention, and confirmed by a new test
      (`test_format_patient_summary_never_includes_missing_data_flags`) that plants a
      distinctively-marked flagged value and asserts the marker never reaches the formatted
      prompt text. Threaded through `assembly.py` (3 new optional kwargs, default `None`,
      mirroring Phase 13's `*_source_id` pattern exactly) and `orchestrate.py`.
      `src/digital_twin/retrieval.py`'s `get_twin_domain()` gained a `"missing_data"` key.
      `migrations/versions/99afb947e9cf_...py` (generated via autogenerate against a copy of the
      real DB, verified lossless on the copy first, then applied to the real
      `data/processed/twin.db` for real -- same "test on a copy first" discipline as every prior
      migration).
- [x] `api/schemas.py`/`api/main.py` -- `DomainEmbedding`/`DomainResponse`/`DomainTraceResponse`
      each gained a `missing_data: dict | None` field, populated everywhere `source_id` already
      is (full-twin, per-domain, trace).
- [x] `scripts/run_simulated_gap_demo.py` (new) -- the gap-injection demo: copies one real EMR
      bundle (strips its Condition + DocumentReference entries), one real wearable subject's
      folder (deletes one session subfolder outright), and the real VCF (corrupts one sample's
      first-variant genotype call to `"./."`) into a throwaway temp directory, re-runs each real
      pipeline against its own corrupted copy with its own isolated in-memory DB session (never
      `db=None`, which would otherwise fall back to the real database -- see
      `log_audit_event()`'s own docstring), and confirms each domain's detector actually fires on
      the gap that was injected into it. Never touches `data/raw/` or the real
      `data/processed/twin.db`. Writes its result to `data/processed/simulated_gap_demo.json`
      (gitignored and dockerignored -- a locally-generated run artifact, not something to bake
      into the image) with a top-level `"label": "SIMULATED GAPS - demo only"`. Run manually:
      `python scripts/run_simulated_gap_demo.py`.
- [x] `GET /demo/simulated-gaps` (new, read-only, same posture as every other endpoint -- it only
      ever reads the one JSON file the script already wrote, never runs anything itself) -- 404
      if the script hasn't been run yet.
- [x] `app/main.py` -- each digital-twin domain panel gained a "⚠️ Data quality flags" box (only
      shown when `missing_data.flagged` is true) right under its clinical summary, separate from
      the Provenance expander; a new "Simulated Gaps Demo" top-level tab reads
      `/demo/simulated-gaps` and renders it behind an unmistakable `st.error("🚧 SIMULATED GAPS -
      demo only 🚧")` banner plus a caption restating it's never real patient data -- the
      "clearly-labeled" display the user asked for.
- [x] Backfilled all 5 real patients to a new version=3 twin (same positional demo-convention
      pairing used since Phase 4; versions 1/2 and the 2 hypotheses citing version=1 untouched)
      so the live demo actually reflects the new detector. Genuinely interesting real result,
      not injected: EMR and genomics came back clean (`flagged: false`) for every real patient,
      but wearable correctly flagged several real patients' "Final"/"Midterm 2" sessions as
      having no tagged button-press events -- a real, previously-only-documented-in-prose gap in
      the actual Wearable Exam Stress Dataset (see Phase 2's own completed notes), now surfaced
      as an explicit, queryable flag instead of only PROGRESS.md text.
- [x] Tests added across every layer: unit tests for all three `detect_missing_*_data()`
      functions (every flag condition, and the "flags nothing" clean case) in each pipeline's own
      test file; an end-to-end assertion that every real pipeline run sets `missing_data` on its
      output; `tests/test_digital_twin.py`/`test_digital_twin_orchestrate.py` -- threading
      through assembly/orchestration; `tests/test_fusion_layer.py` -- the prompt-exclusion
      guarantee described above; `tests/test_api.py` -- `missing_data` in every relevant
      endpoint's shape/isolation checks, plus `/demo/simulated-gaps`'s 404/200 behavior (via
      `monkeypatch` on `api.main.SIMULATED_GAP_DEMO_PATH`, not depending on real repo state);
      `tests/test_simulated_gap_demo.py` (new) -- runs the real gap-injection script end-to-end
      (no mocking, same convention as every other pipeline test) and confirms every domain's
      detector fires on its injected gap; `tests/test_app_ui.py` -- the Simulated Gaps Demo tab's
      clear labeling and its "not run yet" message, via the same monkeypatched-`requests.get`
      `AppTest` harness Phase 13 introduced.
- [x] Verified end-to-end in Docker across the established 3-scenario convention (schema-
      affecting change): baked-in DB with no volume mount (`missing_data` correct for a real
      patient, including the real wearable flag; `/demo/simulated-gaps` correctly 404s since the
      demo JSON isn't baked into the image -- `.dockerignore` gained an explicit exclusion for
      it, the same way `twin.db` has a deliberate, separate exception); `docker compose up`'s
      volume-mounted DB (same `missing_data` check, plus `/demo/simulated-gaps` now correctly
      200s since the host's locally-generated file is visible through the volume); a genuinely
      fresh `DATABASE_URL` with no existing file (confirmed all three migrations now run in
      order from the log output -- baseline, then `source_id` columns, then `missing_data`
      columns).

**Phase 15 -- Identity-mapping table**: third of the user's five requested fixes (phase order:
Alembic, query/trace layer, missing-data -- done -- then identity mapping, then real genomics,
then run-from-the-app). The user chose option A explicitly: persist the current positional
pairing in a persisted, append-only, audit-logged table with `mapping_method="demo-convention"`
and prominent disclaimer language; do **not** generate any linked synthetic data (the second
option from Phase 13's own framing -- generating wearable/genomic data for the same Synthea
patients -- was declined, not deferred; nothing in this phase touches `data/raw/` or creates any
new synthetic records)
- [x] `src/governance/models.py` -- new `IdentityMapping` model: `patient_id`,
      `emr_patient_id`, `wearable_subject_id`, `genomic_sample_id`, `mapping_method`,
      `mapped_by`, `mapped_at` -- exactly the schema the five-fixes message specified. Append-
      only, same convention as `AuditLogEntry`/`DigitalTwin`: never updated or deleted in place,
      a changed mapping is always a new row, so the full history of how a correspondence was
      ever asserted stays reviewable. The model's own docstring carries the full, unabbreviated
      "these are three independent public datasets, not the same real person" disclaimer.
- [x] `src/governance/identity_mapping.py` (new) -- `record_identity_mapping()` (writes one row,
      also logs an `audit_log` row with `pipeline_stage="identity_mapping"`, same convention as
      every other write path in this project); `get_current_identity_mapping()` (append-only
      read convention: "current" means the latest row by `mapped_at` for that `patient_id`, not
      the only row); `get_all_current_identity_mappings()`; `build_id_mappings_for_orchestration()`
      (reshapes the current mappings into the exact `id_mappings` list-of-dicts shape
      `src.digital_twin.orchestrate.orchestrate_twins_for_cohort()` already expects, so a future
      cohort re-assembly can read this persisted table instead of a freshly hand-written ID
      list). `DEMO_CONVENTION_DISCLAIMER` is the one literal disclaimer string, defined once and
      reused everywhere this mapping is shown (the model docstring, the API response, the UI) so
      the wording can never quietly drift between those surfaces.
- [x] `migrations/versions/309fe70242fa_add_identity_mappings_table.py` (generated via
      autogenerate against a copy of the real DB, verified lossless on the copy first -- same
      "test on a copy first" discipline as every prior migration -- then applied to the real
      `data/processed/twin.db` for real).
- [x] `scripts/seed_identity_mappings.py` (new, committed -- not a scratch one-off, since this
      mapping is now part of the project's permanent mechanism) -- replaces the ad hoc
      positional list that used to live only as copy-pasted ID arrays scattered across one-off
      backfill scripts and `tests/test_digital_twin_orchestrate.py`'s module constants with one
      script that writes the *same* pairing down into the persisted table, with
      `mapping_method="demo-convention"` and `mapped_by="scripts/seed_identity_mappings.py"`.
      Run against the real database for real: all 5 rows recorded, matching the exact pairing
      used since Phase 4 (patient-1..5 <-> the 5 EMR bundles in discovery order <-> S1..S5 <->
      HG00096/97/99/100/101), each with a corresponding `identity_mapping` audit_log row.
- [x] `GET /patient/{id}/identity-mapping` (new, read-only) -- the current mapping plus
      `disclaimer` (the exact `DEMO_CONVENTION_DISCLAIMER` text, so a caller never has to look
      elsewhere for the caveat); 404 if no mapping has ever been recorded for that patient_id.
- [x] `app/main.py` -- the Digital Twin tab now shows a prominent `st.warning(...)` banner
      (mapping_method + when it was recorded + the full disclaimer text) right under the twin's
      own header, before any domain content -- every viewer sees the caveat first, not buried in
      an expander.
- [x] Tests: `tests/test_governance.py` -- `record_identity_mapping()` persists correctly and
      logs its audit row; `get_current_identity_mapping()`'s append-only "latest wins" semantics
      (recording a second mapping never touches the first row, both coexist); 404-equivalent
      None case for an unmapped patient; `get_all_current_identity_mappings()`'s per-patient
      latest-only, sorted result; `build_id_mappings_for_orchestration()`'s exact shape match
      against what `orchestrate_twins_for_cohort()` expects; a direct assertion that the
      disclaimer text actually says the thing it's supposed to say ("independent public
      datasets", "not the same real person", "not real linked patient data"), not a vague,
      hedged sentence. `tests/test_api.py` -- the endpoint's 200 shape, latest-mapping-wins
      behavior, and 404 for an unmapped patient; added the new endpoint to the existing
      real-database identifier-leak test's path list (the UUID carve-out already covers
      `emr_patient_id`, so no new exception needed). `tests/test_app_ui.py` -- the disclaimer
      banner actually renders on the Digital Twin tab.
- [x] Verified end-to-end in Docker across the established 3-scenario convention (schema-
      affecting change): baked-in DB with no volume mount, `docker compose up`'s volume-mounted
      DB, and a genuinely fresh `DATABASE_URL` with no existing file (confirmed all four
      migrations now run in order: baseline, `source_id` columns, `missing_data` columns,
      `identity_mappings` table).
- [x] Added a note to this file's Known Issues (see below) that `audit_log.source_file` still
      stores the raw, name-bearing Synthea filename -- Phase 13's `redact_source_file()` only
      redacts it at the API response boundary (read time), not in the column itself (write
      time) -- per the user's explicit instruction to document this honestly rather than let the
      Phase 13 fix read as a complete resolution.

**Phase 16A -- Clinician-facing redesign, data foundation**: new initiative, requested
separately from the five-fixes plan -- redesign the UI for a non-technical clinical user (a
doctor or pharmacist) and add per-patient "Ask" question answering with traceable evidence. The
identity-mapping phase (15) stays as-is; this is additive. Broken into 5 sub-phases (A-E) per a
plan the user explicitly approved, with 4 design decisions confirmed up front (age-without-
birthDate, labs included in the persisted timeline, Q&A audit logging scope, and that
`POST /patient/{id}/ask` is a deliberate first exception to this API's "nothing runs on
request" rule -- see 16B). Phase A is the data foundation: nothing user-facing changes yet.
- [x] **Age without ever persisting a date of birth.** `src/emr_pipeline/deidentify.py` has
      dropped `birthDate` outright since Phase 1 (`PHI_DEMOGRAPHIC_FIELDS`) -- correct per
      Safe Harbor, but it meant nothing downstream could ever compute "age at onset" either,
      since the one value that math needs was already gone. `src/emr_pipeline/
      demographics_summary.py` (new) computes `age_in_years(birth_date, as_of)` once, at the
      moment `run_emr_pipeline_for_patient()` still holds the raw, pre-scrub birthDate (read
      into a bare local variable, used only for this arithmetic, never attached to any object
      the function returns) -- the derived integer age is the only thing that ever survives
      past that point. Safe-Harbor-consistent: age in years is a permitted demographic; a full
      date of birth is not. `extract_sex()` (same module) prefers the US Core `birthsex`
      extension over the general `gender` field, falling back to `gender` -- both already
      survive de-identification unchanged (neither is in `PHI_DEMOGRAPHIC_FIELDS`), so this can
      run on already-de-identified demographics.
- [x] **`current_age_years` is anchored to the patient's own most recent recorded event/note
      date, not "today".** There's no meaningful "today" for retrospective synthetic data --
      only whenever this patient's own last recorded fact happened to occur (confirmed by the
      user as an acceptable anchor for this historical synthetic demo; a real deployment over
      live data would anchor to the actual current date instead).
- [x] `src/emr_pipeline/models.py` -- `ClinicalEvent`/`ClinicalNote` each gained `resource_id`
      (the source FHIR resource's own `.id` -- Condition/MedicationRequest/Observation/
      DocumentReference -- the citation target patient Q&A evidence will point at) and
      `age_at_event_years`/`age_at_note_years` (the only age representation either dataclass
      ever carries). `fhir_loader.py`'s four resource-handler functions now capture
      `resource.get("id")`; `nlp_extraction.py`'s note-derived events now carry their source
      note's `resource_id` forward. Found and fixed a real bug while wiring this up:
      `deidentify.py`'s `deidentify_patient_record()` rebuilds a fresh `ClinicalNote` per note
      (to attach the scrubbed text) but wasn't carrying `resource_id` forward onto the rebuilt
      object -- every note's resource_id was silently becoming `None` after de-identification,
      caught immediately by testing against real data before it ever reached a persisted row.
- [x] `src/governance/time_display.py` -- `DISPLAY_DATES` (env var, default `"relative"`) and
      `format_event_date()`: `"age N (about M years ago)"` by default, never a real calendar
      date; `DISPLAY_DATES=absolute` opts into showing the real (Synthea-synthetic) date
      instead, acceptable only because nothing in this demo is a real person's real history.
      Internally every date stays the real UTC/ISO string regardless of this setting -- it only
      controls what a person-facing view ever renders.
- [x] `src/digital_twin/models.py` -- `DigitalTwin` gained a `demographics` JSON column
      (`{"sex", "current_age_years"}`, never a date of birth); two new tables,
      `ClinicalEventRecord`/`ClinicalNoteRecord` -- the persisted EMR timeline/note evidence
      that previously existed only transiently inside one `run_emr_pipeline_for_patient()` call
      before being discarded once the embedding/summary/missing_data it fed were computed. Both
      tied to `twin_version` (matching `DigitalTwin.version`), append-only, same convention as
      every other table in this project. Lab events are persisted here (so a future "what was
      their last glucose" question can be answered) even though Phase 9's plain-language
      summary card still deliberately excludes them -- per the user's explicit confirmation.
- [x] `src/digital_twin/clinical_evidence.py` (new) -- `persist_clinical_events()` (writes one
      row per event/note, tagged with the twin version they belong to);
      `get_clinical_events()`/`get_clinical_notes()` (default to the patient's current twin
      version, sorted chronologically with undated last -- same ordering convention as
      `timeline_builder.py`'s own `build_timeline()`); `get_clinical_event_by_id()`/
      `get_clinical_note_by_id()` (direct lookups 16B's citation-whitelist check will use).
      `src/digital_twin/assembly.py` gained an optional `demographics` kwarg;
      `orchestrate.py`'s `orchestrate_twin_for_patient()` now calls `persist_clinical_events()`
      right after assembling the twin, using the twin's own freshly-assigned version.
- [x] `migrations/versions/c07eb8be84dc_...py` (generated via autogenerate against a copy of
      the real DB, verified lossless on the copy first, then applied to the real
      `data/processed/twin.db` for real).
- [x] Backfilled all 5 real patients to a new version=4 twin (same positional demo-convention
      pairing used since Phase 4; versions 1-3 and the 2 hypotheses citing version=1 untouched)
      so the real database actually has demographics + persisted EMR evidence to build 16B-16D
      against: 5647 `clinical_events` rows and 184 `clinical_notes` rows across the 5 patients,
      each twin's `demographics` populated (e.g. patient-1: `{"sex": "M", "current_age_years":
      65}`).
- [x] Tests added across every new piece: `age_in_years()`'s boundary cases (exact/before/after
      birthday, partial birthDate, malformed input, a reference date before birth);
      `extract_sex()`'s birthsex-over-gender preference; `format_event_date()`'s relative vs.
      absolute modes and every missing-data/missing-age combination;
      `run_emr_pipeline_for_patient()` never returning a birthDate, and correctly annotating
      every structured event's/note's age and resource_id against real patient data;
      `persist_clinical_events()`/`get_clinical_events()`/`get_clinical_notes()`'s round-trip
      correctness, append-only-across-versions behavior, chronological sorting, and by-id
      lookups; an end-to-end orchestration test confirming `twin.demographics` and the
      persisted evidence tables are both populated correctly for a real patient; a dedicated
      real-data privacy sweep confirming no persisted `clinical_events`/`clinical_notes` row
      contains any of that patient's actual raw identifiers (same deny-list convention as the
      existing EMR-pipeline and API-level PHI checks, extended to this new table).
- [x] Verified end-to-end in Docker across the established 3-scenario convention (schema-
      affecting change): baked-in DB with no volume mount (direct query confirmed the backfilled
      `demographics` and `clinical_events` row count are present); `docker compose up`'s
      volume-mounted DB (same row-count check against the live host database); a genuinely
      fresh `DATABASE_URL` with no existing file (confirmed all five migrations now run in
      order from the log output -- baseline, `source_id`, `missing_data`, `identity_mappings`,
      then this phase's `demographics`/`clinical_events`/`clinical_notes`).
- [x] No UI or API changes in this sub-phase -- `demographics`/the new evidence tables aren't
      exposed through any endpoint yet (Phase 16C); existing endpoints/UI are unaffected and
      every pre-16A test still passes unchanged.

**Phase 16B -- Clinician-facing redesign, patient Q&A backend**: `src/patient_qa/` -- a Claude
tool-use loop that answers one clinician's question about one specific, already-selected
patient, grounded entirely in that patient's own stored records. A genuinely different
capability from Phase 5's fusion layer (which reasons over a *cluster's* structured embedding
summary to produce a research hypothesis, via a single forced tool call) -- this is multi-turn,
per-patient, and the first thing in this API that calls Claude live, on request. Two real bugs
were found and fixed by actually exercising this against real data and a real container, not
just the mocked automated suite -- see below.
- [x] `src/patient_qa/tools.py` -- `PatientToolkit`, constructed once per question, closed over
      exactly one `patient_id` (and `version`). This is the actual mechanism behind "answers
      must not include other patients' data": there is no parameter anywhere in this module a
      tool call could use to ask about a different patient -- not a prompt instruction Claude
      could ignore, but a structural impossibility. Lookup methods: `get_demographics`
      (sex/current_age_years, never a birthDate), `get_conditions`, `get_medications`,
      `get_symptoms`, `get_labs`, `get_notes` (de-identified excerpts),
      `get_wearable_summary`/`get_genomic_summary` (the existing domain summaries, not new
      per-window/per-pathway-gene evidence -- deliberately coarser than the EMR timeline, per
      the original plan), `get_data_quality_flags` (only domains actually flagged). Every
      lookup's results get a stable `evidence_id` and are remembered in
      `PatientToolkit.surfaced_evidence` -- the whitelist a final answer's citations are
      checked against.
- [x] **Real bug #1, found running `scripts/run_patient_qa_question_sweep.py` against real
      data for the first time:** `get_conditions()`/`get_medications()` initially returned
      *every* persisted event of that type regardless of source, including note-derived
      diagnosis/medication matches -- `nlp_extraction.py`'s "first significant word" heuristic,
      which occasionally produces a generic non-clinical word ("history", "social") instead of
      an actual diagnosis (already documented as harmless-when-mean-pooled-into-an-embedding
      since Phase 9, which is exactly why `src/emr_pipeline/summary.py`'s plain-language
      summary card already filters to `source == "structured"` only for these two event types).
      Before the fix, `get_conditions()` for one real patient returned 752 "conditions" (mostly
      noise); after filtering to match Phase 9's existing rule exactly, 43. Nearly every
      question in the first live sweep run came back "I couldn't find that in this patient's
      records" even for "What conditions does this patient have?" -- not a hallucination-
      whitelist failure, but Claude correctly declining to confidently cite a wall of garbage.
      Symptoms are exempt from this filter (always note-derived, always from the clean, curated
      `SYMPTOM_LEXICON`, same as Phase 9).
- [x] `src/patient_qa/reasoning.py` -- the tool-use loop (`tool_choice={"type": "any"}` so
      Claude can never slip a plain-text reply past the citation check; capped at
      `MAX_TOOL_ITERATIONS=6`, degrading to the fallback if exceeded) and the traceability
      guarantee, generalized from Phase 5's single-forced-tool-call version to this module's
      multi-turn case: every citation in a final `answer_question` call must be an
      `evidence_id` the toolkit actually surfaced earlier in *that* conversation, or the whole
      answer is rejected (`UngroundedAnswerError`) -- "reject, don't repair," same posture as
      Phase 5 toward a hallucinated `source_embedding_id`. `found=False` always means the exact
      fixed `CANNOT_FIND_MESSAGE` ("I couldn't find that in this patient's records.") string,
      regardless of whatever text Claude may have drafted -- guaranteed by code, not by the
      model following instructions. `answer_patient_question_and_log()` wraps this with audit
      logging (`pipeline_stage="patient_qa"`) that a question was asked and which model
      answered it -- **never the question text itself**, per the user's explicit instruction
      (a distinct audit `action` value,
      `answer_patient_question_rejected_ungrounded_answer`, for the rejected case, so that
      failure mode is visible in the audit trail without ever risking a half-formed unsafe
      answer leaking into it).
- [x] `src/patient_qa/rate_limit.py` -- `RateLimiter`/`patient_qa_rate_limiter`: one global
      fixed-window per-minute counter (`PATIENT_QA_RATE_LIMIT_PER_MINUTE`, default 10) -- not
      keyed per caller, since there's no caller identity to key on without authentication. Per
      the user's explicit instruction: this and the `ENABLE_PATIENT_QA` flag below exist
      specifically because there's still no authentication anywhere in this API, and this
      endpoint is the first one that costs real money per call.
- [x] `POST /patient/{id}/ask` (`api/main.py`) -- gated behind `ENABLE_PATIENT_QA` (env var,
      default on for the local demo) and `patient_qa_rate_limiter`. Checks, in order: feature
      enabled (403) -> twin exists (404) -> rate limit (429) -> API key configured (503) ->
      only then calls Claude.
- [x] **Real bug #2, found running this in Docker (not caught by the mocked pytest suite,
      which never tested against an environment with no `ANTHROPIC_API_KEY` at all):** the
      Anthropic client was originally built via `Depends(get_qa_client)`, a FastAPI dependency
      -- which FastAPI resolves (constructing a real client) for *every* request before the
      route body runs, regardless of the `ENABLE_PATIENT_QA`/twin-exists/rate-limit checks
      inside it. A container with no `ANTHROPIC_API_KEY` configured (true by default: `.env`
      is both gitignored and dockerignored, so a fresh image never has one baked in) turned
      every one of those checks into an unconditional 500, including `ENABLE_PATIENT_QA=false`
      and an unknown patient_id -- the exact opposite of "gracefully disabled." Fixed by making
      `get_qa_client()` a plain function called explicitly inside the route body, *after* those
      three checks, with its own `RuntimeError` -> 503 handling -- confirmed by reproducing the
      exact failing requests against a rebuilt container afterward (403/404/503 now, not 500).
      Tests were updated to monkeypatch `api_main.get_qa_client` directly (a plain function)
      instead of `app.dependency_overrides` (which only intercepts declared `Depends(...)`
      parameters, and would have hidden this exact bug from the test suite the same way it hid
      it from local testing) -- plus two new regression tests asserting 403 and 503 fire
      correctly with no API key configured at all.
- [x] **Documented per the user's explicit instruction:** only already-de-identified evidence
      (`src.digital_twin.clinical_evidence`, scrubbed by Phase 1's de-identification before it
      was ever persisted -- see `src/patient_qa/tools.py`'s module docstring) is ever sent to
      the Claude API for this feature. Real (non-synthetic) patient data would need an
      appropriate data-processing agreement with the model provider, and real authentication in
      front of this endpoint, neither of which this project has or claims to have -- see Known
      Issues.
- [x] Tests: `tests/test_patient_qa.py` (new, 17 tests) -- grounded answer with a valid
      citation; the exact `CANNOT_FIND_MESSAGE` wording regardless of Claude's drafted text;
      rejection of a fabricated citation and of `found=true` with no citations at all; the loop
      degrading safely when Claude calls no tool or never answers within
      `MAX_TOOL_ITERATIONS`; multiple tool calls across turns all becoming valid citation
      targets; `PatientToolkit` never returning another patient's evidence (and the same
      guarantee through the full `answer_patient_question()` path, same question asked of two
      different patients); audit logging without the question text, and the distinct rejected-
      answer audit action; the structured-only noise filter (regression test for real bug #1);
      `get_data_quality_flags()`/`get_demographics()` correctness; `RateLimiter`'s window/reset
      behavior. `tests/test_api.py` (+14 tests) -- the endpoint's grounded-answer shape
      (including `date_display`), not-found response, graceful (not-500) handling of a
      fabricated citation, 404/403/429, cross-patient isolation at the API layer, and the two
      new regression tests for real bug #2 (403 and 503 with no API key configured, in that
      order, never masked by a 500); extended the existing real-database identifier-leak test
      to `POST /ask` and its evidence panel (mocked Claude client echoing back every piece of
      real persisted evidence for every real patient, so a leak in the underlying data would
      still surface here even without a live model call).
- [x] **Live verification, per the user's explicit test requirement ("ten example questions on
      the real 5 patients") -- partially completed, blocked on account credits.**
      `scripts/run_patient_qa_question_sweep.py` (new, committed, matching
      `scripts/run_simulated_gap_demo.py`'s "manual script, not part of the automated suite"
      convention -- a live sweep across 5 patients x 10 questions is real cost and genuinely
      nondeterministic model behavior, not something to gate CI on) ran against the real
      `ANTHROPIC_API_KEY` and real database; got partway through patient-4 (of 5) before hitting
      `anthropic.BadRequestError: Your credit balance is too low to access the Anthropic API`
      -- a billing issue, not a bug in this feature. This run is exactly what surfaced real bug
      #1 above (before the fix, almost every answer came back "not found"); after the fix,
      spot-checked results were correctly grounded (e.g. "What is this patient's sex and
      approximate age?" -> "This patient is male, approximately 65 years old." with 1 citation,
      for all patients reached) or correctly "not found" (e.g. "Has this patient been diagnosed
      with diabetes?" for patients without that diagnosis). **Needs a full re-run once the
      account has credits again** -- not yet done for all 5 patients x all 10 questions; see
      Next Steps.

**Testing workflow change (start of Phase 16C, per explicit user instruction)**: to keep
iteration fast for the remaining sub-phases, (1) Docker verification is deferred to the final
sub-phase (16E) instead of repeated every sub-phase; (2) `pytest-xdist` was installed
(`requirements.txt`) so tests can run in parallel (`-n auto`); (3) every test that runs a real
ML pipeline (Bio_ClinicalBERT, the wearable LSTM, or PLINK/SnpEff/gseapy) is now marked
`@pytest.mark.slow` (registered in a new `pytest.ini`), so `-m "not slow"` skips them during
development; (4) the full suite, including slow tests, still runs once before every commit, and
the privacy/no-names/citation-whitelist tests are always run regardless of marker filtering.
Markers had to be added as plain `@pytest.mark.slow` decorators on each test function, not
dynamically inside a shared fixture (the more "elegant"-looking option) -- `-m` deselection
happens at collection time, before any fixture body ever runs, so a marker added inside a
fixture can't actually prevent `-m "not slow"` from still triggering that fixture's slow setup
for any other, unmarked test in the same file that depends on it. Marked 79 tests across
`test_emr_pipeline.py`, `test_wearable_pipeline.py`, `test_genomics_pipeline.py`,
`test_digital_twin_orchestrate.py`, `test_governance.py`, and `test_simulated_gap_demo.py` --
including the real-pipeline-dependent privacy tests themselves (`test_no_phi_fields_remain_
after_deidentification`, `test_phi_check_on_real_deidentified_emr_output_finds_no_actual_
patient_identifiers`, `test_persisted_clinical_evidence_contains_no_raw_patient_identifiers`),
since the pre-commit full-suite run (point 4 above) is what actually guarantees those always
run, not a slow-marker exemption that would otherwise leave their shared pipeline fixtures
running anyway for no benefit. `-m "not slow"` cut the local suite from ~267s to ~17s.

**Phase 16C -- Clinician-facing redesign, new read endpoints**: `GET /patient/{id}/summary` and
`GET /patient/{id}/timeline` -- the data behind the redesigned UI's "Summary" and "Timeline"
tabs (16D). Both are plain reads, no reasoning or LLM involvement (that's 16B's separate
capability); both build on the same persisted EMR evidence (`clinical_events`/`clinical_notes`,
Phase 16A) Ask already reads from, so all three (Summary/Timeline/Ask) now present a
consistent view of a patient's data.
- [x] `src/digital_twin/clinical_evidence.py` gained `get_clean_clinical_events()` --
      `get_clinical_events()` minus the note-derived diagnosis/medication noise Phase 16B's
      real bug #1 found, now defined once, in the one module that persists and retrieves this
      data, rather than re-implemented inline in `src/patient_qa/tools.py`. `PatientToolkit.
      get_conditions()`/`get_medications()` were refactored to call this shared helper instead
      of duplicating the filter -- same behavior, one less place for that rule to drift.
- [x] `src/digital_twin/patient_summary.py` (new) -- `build_patient_summary()`: distinct
      conditions/medications, each labeled with when it was *first* recorded (the earliest-
      dated occurrence of that exact text, not every later encounter re-mentioning it); symptoms;
      a one-line wearable summary paired with its own fixed "not a pain measure" caveat; a
      one-line genetics summary -- the user's own required exact wording,
      `"No notable findings in the genetic data available."`, whenever there's no elevated
      pathway signal, paired with a small-sample-data caveat -- never a blank box for either
      domain; a short, single-sentence data-gaps note naming only which domains are flagged
      (`None` if nothing is, so the UI can skip the line entirely); the fixed advisory-only
      notice. `build_patient_timeline()`: every clean clinical event plus every note, merged
      into one chronological list (undated last) -- the full historical record, as opposed to
      the Summary card's deduped "current state" view.
- [x] `GET /patient/{id}/summary` / `GET /patient/{id}/timeline` (`api/main.py`) -- both 404
      for an unknown patient; Timeline returns `entries: []` (not 404) for a twin that exists
      but has no persisted EMR evidence, a real, already-encountered case (every twin assembled
      before Phase 16A). Timeline entries reuse `AskSourceResponse`'s shape (`api/schemas.py`)
      -- the same evidence-record shape Ask's sources already are, so the eventual UI (16D) can
      share one "evidence panel" rendering component across both Ask and Timeline rather than
      needing two.
- [x] Tests: `tests/test_digital_twin.py` (+10) -- `get_clean_clinical_events()`'s filter;
      `summarize_conditions()`'s earliest-occurrence and dated-over-undated preference logic;
      `summarize_data_gaps()`'s flagged-domain listing and `None` case; `build_patient_summary`/
      `build_patient_timeline`'s `None`-for-unknown-patient case and chronological merge.
      `tests/test_api.py` (+15) -- both endpoints' 200 shape against real-shaped fixture data
      (including the genetics "no notable findings" and wearable "no data" exact-text cases,
      and the data-gaps-note-is-`None`-when-clean case), the noise-exclusion regression for
      both, 404s, cross-patient isolation, and extended the existing real-database identifier-
      leak test to cover both new endpoints across all 5 real patients (still passes).
- [x] Verified end-to-end outside pytest against the real database for all 5 real patients
      before writing the formal tests: conditions/medications correctly deduped with plausible
      onset displays (e.g. `"age 48 (17 years ago)"`), genetics/wearable one-liners correct,
      `data_gaps_note` correctly naming the real, already-known wearable gap (Phase 16A's
      backfill), Timeline returning the full 503-entry merged record for patient-1 including
      real de-identified `<PHI>`/`<DATE_TIME>` placeholder text (the correct, safe
      representation of already-scrubbed content, not a leak).
- [x] No Docker verification this sub-phase -- deferred to 16E per the new testing workflow
      (no schema change here either, so nothing would have required it anyway).

**Phase 16D -- Clinician-facing redesign, UI redesign**: `app/main.py` rewritten end to end for
a non-technical clinical reader, replacing the old `Digital Twin | Hypotheses | Audit Log |
Search | Simulated Gaps Demo` tabs with `Summary | Ask | Timeline | AI insights (research
only) | Advanced`, backed by 16A-16C's data/endpoints.
- [x] Found two real gaps in the 16C backend while planning this rewrite, fixed before writing
      any UI code: `build_patient_summary()`/`PatientSummaryResponse`/
      `GET /patient/{id}/summary` never actually included `sex`/`current_age_years`, despite
      being an explicit requirement of the original plan's landing-page spec ("pseudonymous ID
      plus age and sex") -- fixed by switching `build_patient_summary()` to read
      `DigitalTwin.demographics` via `get_twin()` (previously only `get_twin_domain()` was used)
      and adding both fields to the schema/endpoint/function, with new tests. Separately,
      `_format_source()` (`api/main.py`) silently dropped all content for a `get_demographics()`-
      sourced citation (that evidence shape has no `text` field of its own) -- fixed with a
      special-case branch synthesizing `"sex: ..., approximate age: ..."` text for exactly that
      record type, with a regression test (`test_ask_endpoint_source_includes_sex_and_age_for_a_
      demographics_citation`).
- [x] **Summary tab** -- pseudonymous `patient_id` plus age/sex in the header (never a name,
      never a birth date); conditions and medications each with a plain "started about N years
      ago" display (via `format_event_date()`, already built in 16A); symptoms; one-line
      wearable and genetics summaries, each paired with its own fixed caveat text ("not a measure
      of pain"; the small-sample-genetic-data note). The short `data_gaps_note` (16C) and the
      identity-mapping disclaimer both moved off the old large `st.warning()` banner into a
      single collapsed "About this data" expander -- present in the rendered page either way,
      just not demanding attention by default.
- [x] **Ask tab** -- three example-question buttons (`st.session_state` + `on_click` callbacks,
      so clicking one both fills and auto-submits the question) plus a free-text box, both
      calling `POST /patient/{id}/ask`. Every source in the response is rendered as a numbered,
      click-to-expand evidence panel (`_render_evidence_detail()`) showing domain, record type,
      the plain-language date, the de-identified text/excerpt, and any data-quality flag --
      reused as-is for Timeline (below), since both consume the same `AskSourceResponse` shape.
      403/404/429/503/other-non-200 each get their own plain-language message rather than a raw
      status code or stack trace.
- [x] **Timeline tab** -- every entry from `GET /patient/{id}/timeline`, each as a collapsed,
      click-to-open evidence panel via the same shared renderer Ask uses, so the "traceback"
      experience is identical whether a record was reached through Ask or browsed directly.
- [x] **AI insights (research only) tab** -- the old Hypotheses tab's content, under a
      research-only label and an explicit "not a diagnosis or a finding about this one patient
      specifically" warning up top. `_render_hypothesis_sources()` is carried over unchanged in
      its core guarantee: a cluster-level hypothesis can legitimately cite other cohort members'
      embeddings (architecture doc Section 4.2 -- a hypothesis describes a subgroup, not one
      person), so full clinical detail is shown only for the currently selected patient, while
      every other cited patient still gets its identifying citation line (never hidden, since
      that's the actual traceability reference), just never that patient's structured content.
- [x] **Advanced tab** (developer-facing, nested sub-tabs) -- `Technical Detail` (the old
      Digital Twin tab's full content: pipeline_version/summary/Provenance/embedding-chart per
      domain, plus the identity-mapping's raw technical fields, not just its disclaimer),
      `Audit Log`, `Search`, and `Simulated Gaps Demo` -- each carried over with its existing
      behavior/tests unchanged, just relocated out of the primary clinical navigation per the
      plan's explicit "collapsed/separate, for developers" requirement.
- [x] `tests/test_app_ui.py` -- updated for the new tab structure rather than left to rot against
      the old one: added fake `/patient/{id}/summary` and `/patient/{id}/timeline` responses to
      the shared test router (both previously absent, since those endpoints didn't exist when
      this file was first written); renamed/retargeted the identity-mapping-disclaimer test to
      describe the new "About this data" location; added a Summary-tab plain-language content
      test (conditions/age-display/genetics-exact-text/wearable-caveat, and a direct assertion
      that no raw `birthDate`/`birth_date` string ever appears) and an Ask-tab example-question-
      buttons test. The two existing cross-patient-isolation tests (AI insights never leaking the
      other patient's clinical content) and the two Simulated Gaps Demo tests needed no behavior
      changes, only re-verification against the new nested tab location -- confirmed by running
      them, not just by reasoning that nesting shouldn't matter.
- [x] Verified every GET path app/main.py's new code calls, and every field it reads off each
      response, against the real `api/schemas.py`/`api/main.py` and the real summary-builder
      output shapes (`src/wearable_pipeline/summary.py`, `src/genomics_pipeline/summary.py`,
      `src/emr_pipeline/summary.py`) by direct inspection before wiring up the Advanced tab's
      technical-detail renderers -- not just assumed stable from memory of the pre-rewrite file.
- [x] No live browser click-through this sub-phase: the Chrome browser automation extension
      was not connected in this environment. Verified instead via the full `tests/test_app_ui.py`
      suite (which runs the real `app/main.py` script headlessly through Streamlit's own
      `AppTest` framework against hand-built API responses -- not a mock of the UI layer, the
      actual script) plus starting both the real API and the real Streamlit server locally and
      confirming both come up healthy with no exceptions in their logs. A real-browser
      click-through is still worth doing (see Next Steps / the verification checklist handed to
      the user for this phase).

**Phase 16E -- Clinician-facing redesign, final verification** (2026-12-03 to 2026-12-14). The
project was handed over from Ishwarya to Hari at the start of this sub-phase, on a fresh fork
(`origin` = Hari's fork, `upstream` = Ishwarya's repo). Ground rules set by the new owner: no
Claude API calls or anything else that costs money, and never modify or rebuild the real
`data/processed/twin.db` (back it up before any step that could write to it).
- [x] Handoff: Ishwarya's gitignored data (`twin.db`, `chroma_db/`, `simulated_gap_demo.json`,
      `data/raw/wearable/S1-S5`, `data/raw/genomics_snpeff_db/GRCh37.75/`) put in place by
      hand; her upstream commit `a0110f4` (`HANDOFF.md`, `scripts/build_handoff_bundle.py`)
      merged into the working branch. `twin.db` was confirmed to be at the current Alembic head
      (`c07eb8be84dc`) with 5 patients and 20 twin versions, and was backed up (SQLite backup API,
      integrity-checked) to a folder outside the repo before any verification step
- [x] Found and fixed a real Docker bug: the Ask tab could never work under `docker compose`,
      even with a key in `.env`, because `docker-compose.yml` passed only `DATABASE_URL` into
      the `app` container and `.dockerignore` keeps `.env` out of the image -- so the API always
      saw no key and returned 503. Fixed with one line (`ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY:-}`,
      read from `.env` at `docker compose up` time; the key itself is never in a tracked file)
- [x] `scripts/rebuild_demo_db.py` (new) -- one command that rebuilds the demo database from
      `data/raw/`, replacing the hand-run Python-shell steps the database was originally built
      with: pre-flight checks for every input (reports everything missing at once), the
      demo-convention pairing, migrations, identity mappings, twin assembly; refuses a database
      that already has twins unless `--append`; hypotheses only with `--with-hypotheses` (paid);
      `--dry-run` writes nothing. `--dry-run` was run against a copy of the handed-over data:
      every pre-flight check passed, and the 5 pairings it printed match the `identity_mappings`
      stored in the real `twin.db` exactly. A full (writing) run has **not** been done yet -- it
      would write to the real `twin.db`, which was off-limits this sub-phase
- [x] `src/digital_twin/demo_pairing.py` (new) -- the positional demo-convention pairing, now
      discovered from whatever data is on disk instead of hand-typed 5-patient ID lists
      (`scripts/seed_identity_mappings.py` now uses it too). A test confirms it reproduces the
      original pairing exactly
- [x] Fixed a latent ordering bug: `discover_subjects()` sorted wearable subject folders as plain
      strings, so past 9 subjects `S10` would sort before `S2` and silently shift the positional
      pairing. Now sorts by number. The order of the existing S1-S5 is unchanged
- [x] Full test suite green in Docker (302 passed; see Test Status), with both
      `twin.db`-dependent leak tests and every slow test run against **copies** of the real data,
      never the live files -- see Known Issues for why that matters
- [x] Docker 3-scenario check, read-only GET requests only: (1) the database baked into the
      image, no volume -- 5 patients, every endpoint 200, `/demo/simulated-gaps` 404 as designed
      (that JSON isn't baked in); (2) `docker compose up` with the volume-mounted live database --
      same 5 patients and timeline counts, simulated-gaps 200; (3) a fresh empty `DATABASE_URL` --
      startup migration created all 7 tables at head, `/patients` empty, unknown patient 404. The
      baked-in `twin.db`'s sha256 matched the host file exactly
- [x] Found the cause of extremely slow ML runs in Docker on this machine: PyTorch defaulted to
      22 threads (one per CPU Docker reported), and on this Hyper-V VM they mostly contend with
      each other -- one Bio_ClinicalBERT forward pass took 2.3 s at 22 threads vs. 0.054 s at 8
      (measured). With `OMP_NUM_THREADS=8`, the slow EMR test file went from over an hour
      unfinished to 4.7 minutes. Not yet fixed in the project's own config -- see Known Issues
- [x] Real-browser click-through of the redesigned UI (carried over from 16D) -- done by hand
      by the user on 2026-12-14 against the running `docker compose` demo (the Chrome automation
      extension wasn't available in this environment): patient-1's Summary, Timeline, AI
      insights, and Advanced tabs all worked. Not covered: the Ask tab (a live question costs
      money), and patients 2-5 in the browser (their endpoints were checked over HTTP in the
      3-scenario check above)
- [ ] Paid 10-question x 5-patient Ask sweep (carried over from 16B) -- not run (no paid calls
      this sub-phase)

## Test Status

Verified in both environments:

Local venv (`.venv`, Python 3.12):
```
17 passed, 1 warning in 81.15s (0:01:21)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -v`, 2026-08-25), image now
includes the `en_core_web_lg` spaCy download and a Bio_ClinicalBERT pre-fetch, both baked in at
build time so neither re-downloads on container run:
```
17 passed, 1 warning in 244.18s (0:04:04)
```
Only modestly faster than the pre-caching run (299.81s) -- the ~400MB Hugging Face download
accounted for some of the difference, but most of the runtime is genuinely CPU-bound
Bio_ClinicalBERT inference across the ~1,000+ note-derived events per patient (see Known Issues),
not network time. The caching change still did its job: containers no longer depend on network
access to Hugging Face at all once built.

`tests/test_app_startup.py::test_app_starts_and_connects_to_db` -- PASSED
`tests/test_emr_pipeline.py` (16 tests: 1 patient-count check + 3 per-patient checks x 5 patients)
-- PASSED

Local venv, full suite including the new wearable tests (2026-08-26):
```
33 passed, 1 warning in 90.35s (0:01:30)
```
`tests/test_wearable_pipeline.py` (16 tests: 1 subject-count check + 3 per-subject checks x 5
subjects) -- PASSED.

Docker (`docker compose build` then `docker compose run --rm app pytest -v`, 2026-08-26). No new
image layers needed -- torch/numpy/scipy/neurokit2 were already baked in from Phase 0, so the
rebuild only picked up the new source files via `COPY . .`; `data/raw/wearable/` (gitignored, not
in the image) is supplied at runtime by the same `./data:/app/data` volume mount that already
carries `data/raw/emr/`:
```
33 passed, 1 warning in 175.14s (0:02:55)
```
All 33 tests, across all three test files, pass in both environments.

Local venv, full suite including the new genomics tests (2026-09-01):
```
47 passed, 1 warning in 106.91s (0:01:46)
```
`tests/test_genomics_pipeline.py` (14 tests) -- PASSED. PLINK and SnpEff resolved via the local
conda env fallback in `config.py` (`~/miniforge/.../envs/genomics/bin`), not PATH.

Docker (`docker compose build` then `docker compose run --rm app pytest -v`, 2026-09-01). Added
`plink1.9`, `snpeff`, and `default-jre-headless` to `docker/Dockerfile` via `apt-get` (the Debian
`snpeff` package installs the binary as `/usr/bin/snpEff`; `plink1.9` installs as
`/usr/bin/plink1.9`, not `plink` -- `PLINK_BIN`/`SNPEFF_BIN` env vars set in the Dockerfile point
`config.py`'s binary resolution at both explicitly). The SnpEff GRCh37.75 genome database is not
fetched during the Docker build (its usual source, `snpeff.blob.core.windows.net`, was unreachable
from this project's build environment -- same public-mirror situation as the VCF itself); instead
`data/raw/genomics_snpeff_db/GRCh37.75/` (trimmed to chr21-only, ~106MB, gitignored -- see Genomics
data in README.md) is supplied at runtime through the existing `./data:/app/data` volume mount, the
same way `data/raw/wearable/` already works, and `annotation.py` passes it to SnpEff explicitly via
`-dataDir` (added `SNPEFF_DATA_DIR` in `config.py`) rather than relying on SnpEff's own default data
directory, which differs between the local conda install and the Docker image:
```
47 passed in 274.18s (0:04:34)
```
`tests/test_genomics_pipeline.py` (14 tests) -- PASSED in Docker, matching local venv results.
All 47 tests, across all four test files, now pass in both environments.

Local venv, full suite including the new digital twin tests (2026-09-01):
```
52 passed, 1 warning in 104.05s (0:01:44)
```
`tests/test_digital_twin.py` (5 tests) -- PASSED. Runs against an isolated in-memory SQLite
database created per test, not the project's real `data/processed/twin.db`.

Docker (`docker compose build` then `docker compose run --rm app pytest -q`, 2026-09-01). No new
system dependencies needed for this phase (`src/digital_twin/` only uses SQLAlchemy, already in
the image) -- rebuild only picked up the new source files via `COPY . .`:
```
52 passed in 240.41s (0:04:00)
```
All 52 tests, across all five test files, pass in both environments.

Local venv, full suite including the new orchestration test (2026-09-01):
```
53 passed, 1 warning in 143.21s (0:02:23)
```
`tests/test_digital_twin_orchestrate.py` (1 test) -- PASSED. Runs the real EMR/wearable/genomics
pipelines end-to-end for one explicit patient/subject/sample ID triple (no mocking), against an
isolated in-memory SQLite DB.

Docker (`docker compose build` then `docker compose run --rm app pytest -q`, 2026-09-01). No new
system dependencies needed for this phase:
```
53 passed in 374.98s (0:06:14)
```
All 53 tests, across all six test files, pass in both environments. The Docker run is noticeably
slower than local venv (375s vs. 143s) here specifically because `test_digital_twin_orchestrate.py`
now runs the full wearable cohort pipeline (150-epoch LSTM training, CPU-only in the container) in
addition to the already-CPU-bound EMR Bio_ClinicalBERT inference -- both now happen in the same
test run rather than across separate test files.

Also ran `orchestrate_twins_for_cohort()` outside pytest, for all 5 patients against the project's
real `data/processed/twin.db` -- see Phase 4 completed notes above for the result.

Local venv, full suite including the new fusion layer tests (2026-09-01):
```
65 passed, 1 warning in 148.40s (0:02:28)
```
`tests/test_fusion_layer.py` (12 tests) -- PASSED. No live `ANTHROPIC_API_KEY` needed to run the
suite -- `generate_hypothesis()` is exercised against a mocked `anthropic.Anthropic` client
throughout.

Docker (`docker compose build` then `docker compose run --rm app pytest -q`, 2026-09-01). No new
system dependencies (`scikit-learn`/`tenacity`/`jsonschema` are pure-Python, picked up by the
existing `pip install -r requirements.txt` step):
```
65 passed in 308.46s (0:05:08)
```
All 65 tests, across all seven test files, pass in both environments.

Also verified live against the real Claude API (outside pytest, `ANTHROPIC_API_KEY` from `.env`):
one direct `generate_hypothesis()` call, then `run_fusion_layer_for_cohort()` for all 5 real
digital twins -- see Phase 5 completed notes above.

Local venv, full suite including the new governance tests (2026-09-02):
```
74 passed, 1 warning in 203.69s (0:03:23)
```
`tests/test_governance.py` (9 tests) -- PASSED.

Docker (`docker compose build` then `docker compose run --rm app pytest -q`, 2026-09-02). No new
system dependencies (`fairlearn` is pure-Python, picked up by the existing
`pip install -r requirements.txt` step):
```
74 passed in 543.63s (0:09:03)
```
All 74 tests, across all eight test files, pass in both environments. Slower than local venv here
specifically because `test_governance.py`'s audit-log tests re-run the real EMR/wearable/genomics
pipelines (CPU-bound in the container, same as `test_emr_pipeline.py` etc.) on top of everything
those files already run.

Note: because `run_emr_pipeline_for_patient`/`run_wearable_pipeline`/`run_genomics_pipeline`'s
audit logging falls back to the real `data/processed/twin.db` whenever no `db` is passed (see
Phase 6 completed notes above), and `tests/test_{emr,wearable,genomics}_pipeline.py` were
deliberately left unmodified (per this phase's "don't touch existing pipeline logic" instruction)
rather than updated to inject an isolated session, every full-suite test run appends real rows to
that database's `audit_log` table -- by design (an audit log is supposed to capture every real
invocation, tests included), not a leak or a bug, but worth knowing if `audit_log`'s row count
looks larger than "5 patients x however many phases" would suggest.

Local venv, full suite including the new API tests (2026-09-02):
```
87 passed, 1 warning in 203.23s (0:03:23)
```
`tests/test_api.py` (13 tests) -- PASSED.

Docker (`docker compose build` then `docker compose run --rm app pytest -q`, 2026-09-02). No new
system dependencies (`requests` is pure-Python, picked up by the existing
`pip install -r requirements.txt` step):
```
87 passed in 535.44s (0:08:55)
```
All 87 tests, across all nine test files, pass in both environments.

Also verified for real, outside pytest: both Docker services running together (`docker compose up
-d`), API endpoints checked via `curl` from the host, and the Streamlit UI driven directly in a
browser -- patient picker, all three domain-filter tabs, and both real Phase 5 hypotheses (correctly
different per patient) all confirmed rendering correctly with no console errors. See Phase 7
completed notes above for detail. Stopped both containers afterward.

**Final full-suite run (Phase 8, 2026-09-02)** -- all 87 tests, across all nine test files, no
changes since Phase 7's run:

Local venv:
```
87 passed, 1 warning in 211.13s (0:03:31)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
87 passed in 443.89s (0:07:23)
```

No failing tests found -- nothing needed fixing.

**Phase 9 -- clinical-language hypotheses (2026-09-02)**, 105 tests across all nine test files (18
new: 3 EMR summary tests, 5 genomics summary tests (parametrized), 8 wearable summary tests, 1
digital twin summary test, plus fusion_layer's formatting tests rewritten/expanded):

Local venv:
```
105 passed, 1 warning in 224.89s (0:03:44)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`), no new dependencies:
```
105 passed in 736.99s (0:12:16)
```

All 105 tests, across all nine test files, pass in both environments.

Also verified for real, outside pytest: dropped and recreated `digital_twins`/`hypotheses` in the
real `data/processed/twin.db` (schema change, no migration tool -- see Phase 9 completed notes),
regenerated all 5 twins and both hypotheses, confirmed zero vector-math markers in the stored
hypothesis text by direct string search, then rebuilt both Docker services and confirmed the new
clinical-language output over both the API (`curl`) and the actual Streamlit UI in a browser.

**Phase 10 (2026-09-02)** -- no code changes, so no new pytest coverage; verified entirely by
directly exercising the built image (see Phase 10 completed notes above for the three checks):
file presence/size inside the image, a direct DB query inside a volume-less container, and a full
HTTP round-trip against a container started with no volume mount at all
(`docker run -p 8010:8000 <image>`, deliberately bypassing `docker compose` so nothing could mask
an empty baked-in database with host data). `docker compose up`'s volume-mounted local-dev
behavior reconfirmed unchanged alongside it.

**Phase 11 (2026-09-02)** -- `render.yaml` isn't Python, and `app/main.py` has no pytest coverage
(it's a Streamlit script, not currently under test), so no new automated tests either; verified
by hand instead (see Phase 11 completed notes above): the YAML parses and matches Render's
documented Blueprint schema field-for-field, and -- the part that actually mattered functionally
-- ran the real Streamlit app locally with `API_BASE_URL` set to a bare `"localhost:8000"` (no
scheme, the exact shape Render's `fromService`/`hostport` produces) against a real running API
container, then loaded it in a browser and confirmed it rendered real patient/hypothesis data
rather than failing on a malformed URL.

**Phase 12 -- Alembic (2026-11-10)**, 6 new tests, all against throwaway `tmp_path` SQLite files:

Local venv:
```
111 passed, 1 warning in 205.20s (0:03:25)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
111 passed in 399.29s (0:06:39)
```

All 111 tests, across all ten test files, pass in both environments. The real
`data/processed/twin.db` was stamped (not migrated -- it already had its tables and data) after
verifying the identical operation on a backed-up copy first: row counts and actual row content
(hypothesis text, per-domain embedding lengths) confirmed identical before and after, both on the
copy and, separately, on the real file once the copy test passed. The Docker image was rebuilt
after stamping, so the baked-in demo database now carries `alembic_version` along automatically;
confirmed in three separate container runs (baked-in DB, `docker compose up`'s volume-mounted DB,
and a genuinely fresh `DATABASE_URL` with no existing file) that all three paths serve correctly --
the first two as a no-op migration check, the third by actually running the baseline migration and
creating the schema from scratch.

**Phase 13 -- Query/trace layer (2026-11-10)**, 53 new tests across four files (11 in
`test_governance.py`: time-display + audit-log retrieval; 6 in `test_fusion_layer.py`:
`parse_embedding_id()` + `get_hypothesis_sources()`; 11 in `test_digital_twin.py`:
`search_twins()`; 25 in `test_api.py`: the 4 new endpoints):

Local venv:
```
164 passed, 1 warning in 210.15s (0:03:30)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
164 passed in 402.94s (0:06:42)
```

All 164 tests, across all ten test files, pass in both environments.

Also verified end-to-end outside pytest: the real `data/processed/twin.db` was migrated (not
stamped -- a genuine schema change this time) to revision `83701f09942d`, adding the 3 nullable
`source_id` columns and backfilling them via a one-off script that re-ran
`orchestrate_twins_for_cohort()` with the same positional demo-convention pairing used since
Phase 4 (never deleting the existing version=1 rows or the 2 hypotheses that cite them -- both
stay queryable exactly as before). See Phase 13 completed notes above for the full UI/Docker
verification detail (AppTest-driven UI exercise, 3-scenario Docker DB check).

**Phase 13 follow-up -- the two confirm-before-proceeding checks (2026-11-10)**, 8 new tests (1
new end-to-end leak test + 5 `redact_source_file()` unit tests in `test_governance.py`, 2 new UI
isolation tests in `tests/test_app_ui.py`, a new test file -- `app/main.py` had no test coverage
before this):

Local venv:
```
172 passed, 1 warning in 220.66s (0:03:40)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
172 passed in 418.30s (0:06:58)
```

All 172 tests, across all eleven test files, pass in both environments. No schema change in this
follow-up, so the 3-scenario DB check wasn't re-run -- just the full suite, in both environments.
See Phase 13 completed notes above for what the two new tests actually found (a real
`source_file` PHI leak, a real cross-patient summary leak in the Hypotheses tab) and how each was
fixed.

**Phase 14 -- Missing-data detection (2026-11-10)**, 26 new tests across six files (4 in
`test_emr_pipeline.py`, 4 in `test_wearable_pipeline.py`, 3 in `test_genomics_pipeline.py`, 2 in
`test_digital_twin.py`/`test_digital_twin_orchestrate.py` combined, 1 in `test_fusion_layer.py`,
6 in `test_api.py`, 2 in `tests/test_simulated_gap_demo.py` (new file), 4 in `test_app_ui.py`):

Local venv:
```
198 passed, 1 warning in 228.63s (0:03:48)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
198 passed in 463.61s (0:07:43)
```

All 198 tests, across all thirteen test files, pass in both environments. Verified end-to-end in
Docker across the established 3-scenario convention (schema-affecting change) -- see Phase 14
completed notes above for the full detail.

Also verified end-to-end outside pytest: ran `scripts/run_simulated_gap_demo.py` for real --
all three domains' detectors correctly flagged their injected gap (confirmed via `curl` against
the real local API too, not just the script's own printed output). Backfilled all 5 real
patients to a new version=3 twin so `data/processed/twin.db` reflects the new detector; row
counts confirmed (15 `digital_twins` rows now: 5 patients x 3 versions; still 2 `hypotheses`,
untouched, still citing version=1 embeddings).

**Phase 15 -- Identity-mapping table (2026-11-11)**, 10 new tests (6 in `test_governance.py`,
3 in `test_api.py`, 1 in `test_app_ui.py`):

Local venv (after confirming all 199 pre-existing tests still passed before adding anything new,
per the user's explicit instruction this phase):
```
208 passed, 1 warning in 236.44s (0:03:56)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
208 passed in 416.58s (0:06:56)
```

All 208 tests, across all thirteen test files, pass in both environments. Verified end-to-end in
Docker across the established 3-scenario convention (schema-affecting change) -- see Phase 15
completed notes above.

Also verified end-to-end outside pytest: ran `scripts/seed_identity_mappings.py` against the
real `data/processed/twin.db` -- all 5 rows recorded with `mapping_method="demo-convention"`,
matching the pairing used since Phase 4 exactly; confirmed the corresponding `identity_mapping`
audit_log rows exist; confirmed `GET /patient/patient-1/identity-mapping` returns the real
mapping plus the full disclaimer text over HTTP, and a 404 for an unknown patient.

**Phase 16A -- Clinician redesign, data foundation (2026-11-11)**, 34 new tests (17 in
`test_emr_pipeline.py`: age/sex computation, resource_id/age annotation, no-birthDate
guarantee; 7 in `test_governance.py`: `format_event_date()`; ~9 in `test_digital_twin.py`:
`demographics` threading, `clinical_evidence.py`'s persist/retrieve/append-only/sort/by-id
behavior; 1 new + 1 extended in `test_digital_twin_orchestrate.py`: end-to-end demographics +
evidence persistence, and the real-data privacy sweep over the new tables):

Local venv:
```
242 passed, 1 warning in 277.51s (0:04:37)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
242 passed in 514.09s (0:08:34)
```

All 242 tests, across all thirteen test files, pass in both environments. Verified end-to-end
in Docker across the established 3-scenario convention (schema-affecting change) -- see Phase
16A completed notes above.

Also verified end-to-end outside pytest: backfilled all 5 real patients to a new version=4
twin; confirmed via direct query that `demographics` is populated for every patient and that
5647 `clinical_events`/184 `clinical_notes` rows now exist, both inside the Docker image (baked
in, scenario 1) and through the volume-mounted host database (scenario 2).

**Phase 16B -- Clinician redesign, patient Q&A backend (2026-11-11)**, 31 new tests (17 in
`tests/test_patient_qa.py`, new file; 14 in `test_api.py`, including 2 regression tests for the
`Depends(...)`-ordering bug):

Local venv:
```
270 passed, 1 warning in 267.10s (0:04:27)
```

Docker (`docker compose build` then `docker compose run --rm app pytest -q`):
```
270 passed in 504.71s (0:08:24)
```

All 270 tests, across all fourteen test files, pass in both environments. No schema change
this sub-phase, so the 3-scenario DB check wasn't re-run -- just the full suite, in both
environments, plus the two real-bug reproductions below.

Also verified end-to-end outside pytest (this is where both real bugs in this phase's completed
notes above were actually found, not in the mocked suite):
1. `scripts/run_patient_qa_question_sweep.py` run against the real `ANTHROPIC_API_KEY` and
   real database -- surfaced real bug #1 (the note-derived noise flooding `get_conditions()`),
   confirmed fixed by spot-checking grounded answers after the fix, then hit a real account
   credit limit partway through patient-4 of 5 (not a bug -- see this phase's completed notes
   and Next Steps for the still-needed full re-run).
2. Rebuilt the Docker image after fixing real bug #2 and reproduced the exact three failing
   requests from before the fix against a fresh container with no `ANTHROPIC_API_KEY`
   configured: `ENABLE_PATIENT_QA=false` now correctly returns 403 (was 500), an unknown
   `patient_id` now correctly returns 404 (was 500), and a real patient with the feature
   enabled but no API key now correctly returns 503 (was 500) -- all three confirmed via direct
   `curl` against the running container, not just inferred from the code change.

**Phase 16C -- Clinician redesign, new read endpoints (2026-11-11)**, 25 new tests (10 in
`test_digital_twin.py`, 15 in `test_api.py`) -- first phase under the new testing workflow
(Docker deferred to 16E; slow tests marked and skippable):

Local venv, fast subset only (`-m "not slow"`, the dev-loop default from here on):
```
210 passed, 79 deselected in 17.17s
```

Local venv, full suite including slow tests (required once before this commit, per the new
workflow):
```
289 passed in 261.14s (0:04:21)
```

All 289 tests, across all fourteen test files, pass. No Docker run this sub-phase (deferred to
16E) and no schema change either, so nothing was skipped that mattered. The privacy/no-names/
citation-whitelist tests were also run explicitly and separately mid-phase (not just as part of
the final full run) after refactoring the shared note-derived-noise filter into
`get_clean_clinical_events()`, since that refactor touched code both Q&A's citation path and
the new endpoints depend on.

Also verified end-to-end outside pytest against the real database for all 5 real patients
before writing the formal tests -- see this phase's completed notes above for the specific
values checked (onset displays, genetics/wearable one-liners, the real wearable data-gap note,
the 503-entry Timeline for patient-1 including real de-identified placeholder text).

**Phase 16D -- Clinician redesign, UI redesign (2026-11-11)**, 5 new tests in
`tests/test_app_ui.py` (2 replacing/retargeting a prior test to the new tab location; 3 net new:
Summary-tab plain-language content, Ask-tab example buttons) plus the two 16D-prep backend bug
fixes' own tests (counted under 16C's/this phase's totals below):

Local venv, fast subset only (`-m "not slow"`, the dev-loop default):
```
215 passed in 21.64s
```

Local venv, full suite including slow tests (required once before this commit, per the
testing-workflow change):
```
294 passed, 9 warnings in 397.31s (0:06:37)
```

All 294 tests, across all fourteen test files, pass. No Docker run this sub-phase (deferred to
16E, per the new testing workflow) and no schema change either. The privacy/no-names/citation-
whitelist tests ran as part of the full suite above; no separate mid-phase re-run was needed
this time since no shared evidence/citation code was touched (only `app/main.py`, a pure HTTP
client of the already-tested API, plus the two small backend fixes noted above, each with its
own dedicated test).

Also verified outside pytest: started the real FastAPI and Streamlit servers locally
(`uvicorn api.main:app` / `streamlit run app/main.py`) and confirmed both come up with no
exceptions in their logs and respond correctly over HTTP (`/health`, `/patients`). A live
browser click-through was not performed this sub-phase -- the Chrome browser automation
extension was not connected in this environment -- so the exact-click verification checklist
handed to the user for this phase is still outstanding on a real browser, though the headless
`AppTest`-based suite above does exercise the real script end to end.

**Phase 16E -- Clinician redesign, final verification (2026-12-14)**, 8 new tests in
`tests/test_demo_pairing.py` (natural subject sort, positional pairing, exact reproduction of
the original 5-patient pairing, rebuild-script dry-run and populated-database guard). Docker
only (no local venv on the new owner's machine); Docker Desktop at ~6 GB RAM, no API key in
the test containers:

Docker, fast subset (`-m "not slow"`, one worker):
```
221 passed, 2 failed, 79 deselected in 53.83s   # before twin.db was handed over
2 passed in 24.89s                              # those 2, re-run once twin.db was in place
```

Docker, slow tests (`-m slow`, one container per file, `OMP_NUM_THREADS=8`):
```
tests/test_emr_pipeline.py              22 passed in 275.70s
tests/test_genomics_pipeline.py         24 passed in 68.38s
tests/test_wearable_pipeline.py         26 passed in 39.98s
tests/test_governance.py                 4 passed in 208.04s
tests/test_simulated_gap_demo.py         1 passed in 61.35s
tests/test_digital_twin_orchestrate.py   2 passed in 240.78s
```

All 302 tests (223 fast + 79 slow), across all fifteen test files, pass. The 2 failures in the
first fast run were both real-database leak tests
(`test_api_responses_never_leak_a_raw_patient_identifier_end_to_end`,
`test_ask_and_evidence_responses_never_leak_a_raw_patient_identifier_end_to_end`) failing only
because `twin.db` hadn't been handed over yet; they passed against a container-local copy of it
afterwards. Every slow test ran against a full copy of `data/` mounted in place of the real one;
the live `twin.db`'s sha256 was identical before and after every step. Not run as a single
`pytest` invocation: at Docker Desktop's original 2 GB the full suite was killed (out of memory,
exit 137) about a third of the way through, and `-n auto` (22 workers) pushed the container to
the edge of its memory limit within minutes and was stopped by hand.

## Known Issues / Blockers

- **Running the test suite against the real `data/` directory writes to the real
  `data/processed/twin.db`** (found in Phase 16E). The slow pipeline tests call
  `log_audit_event()` without a session, which falls back to the project database, and
  `test_ask_and_evidence_responses_never_leak_a_raw_patient_identifier_end_to_end` posts to the
  real `/ask` endpoint (with a mocked Claude client), which writes one audit row per patient.
  So `docker compose run --rm app pytest`, as documented, quietly adds audit rows to the demo
  database each time. Harmless to the demo's content, but it does change the file. 16E worked
  around it by testing against copies (`DATABASE_URL` pointing at a temp copy, or a copied
  `data/` mounted instead of the real one); a lasting fix would point the test session at a
  temporary database by default.
- **PyTorch thread oversubscription in Docker on many-core hosts** (found in Phase 16E). With no
  `OMP_NUM_THREADS` set, torch starts one thread per reported CPU (22 on the new owner's
  machine), and Bio_ClinicalBERT ran about 43 times slower than at 8 threads. This affects
  every EMR pipeline run in Docker -- the slow tests, `scripts/rebuild_demo_db.py`, and any
  future in-app pipeline trigger -- not just tests. Not yet fixed in project config; the likely
  fix is `ENV OMP_NUM_THREADS=8` in `docker/Dockerfile` (or the same in
  `docker-compose.yml`). Until then, pass `-e OMP_NUM_THREADS=8` by hand.
- Docker Desktop needs about 6 GB of RAM for the slow tests (at 2 GB the full suite was killed by
  the out-of-memory killer), and `pytest -n auto` should not be used in Docker on a many-core
  host with limited RAM -- each worker loads its own copy of the NLP models.

- `POST /patient/{id}/ask` (Phase 16B) is the first endpoint in this API that costs real money
  per call and the first with no built-in authentication protecting that cost -- `ENABLE_PATIENT_QA`
  (default on) and a per-minute rate limit (`PATIENT_QA_RATE_LIMIT_PER_MINUTE`, default 10,
  global and not per-caller) are the only guards. Fine for a local, single-user demo; do not
  expose this endpoint beyond localhost or a trusted network without real authentication in
  front of it first, same caveat as every other endpoint, but with real billing exposure on top
  here specifically. Only already-de-identified evidence is ever sent to the Claude API for
  this feature -- using it on real (non-synthetic) patient data would need an appropriate
  data-processing agreement with the model provider in addition to real authentication, neither
  of which this project has.
- A generic Anthropic API error during `/ask` (e.g. `BadRequestError` for an exhausted account
  credit balance, confirmed to happen for real while verifying this phase -- see Phase 16B's
  completed notes) is not caught specially and surfaces as a plain 500, unlike the deliberately-
  handled 403/404/429/503 cases. Not fixed in this phase -- only the specific failure modes the
  user's four approved safeguards called for were handled; a more complete mapping of Anthropic
  SDK exceptions to clean HTTP responses would be a reasonable follow-up if this ever runs
  somewhere a raw 500 for a billing issue would be confusing to a real user.
- The full 10-question x 5-patient live verification sweep (`scripts/
  run_patient_qa_question_sweep.py`) has not yet completed end to end -- it ran out of account
  credits partway through patient-4 of 5. The real bug it was built to catch (note-derived noise
  flooding `get_conditions()`/`get_medications()`) was found and fixed during this same partial
  run; what's still outstanding is confirming all 50 question/patient combinations behave
  correctly after that fix, not finding more bugs with it. Needs a re-run once the account has
  credits again.
- `demographics.current_age_years` (Phase 16A) is anchored to the patient's own most recent
  recorded clinical event or note date, not to "today" -- there's no meaningful "today" for
  this retrospective synthetic data, and the real `birthDate` it was derived from is never kept
  around to recompute against a different reference point later. Confirmed acceptable by the
  user for this historical synthetic demo. A real deployment over live, ongoing patient data
  would anchor "current age" to the actual current date instead, which this project's current
  implementation deliberately does not do.
- The EMR, wearable, and genomics source datasets have **disjoint patient ID spaces** (Synthea
  `Patient.id` UUIDs / wearable "S1".."S5" / VCF sample columns "HG00096" etc.) -- there is no real
  correspondence between "patient 1" in one domain and "patient 1" in another. Every twin assembled
  so far (in tests and in the real `data/processed/twin.db`) uses an arbitrary positional pairing
  chosen at the call site (see Phase 4 completed notes above), not a genuine identity link. Treat
  `data/processed/twin.db`'s current 5 rows as a mechanics demonstration, not 5 real patients'
  actual combined state. **Now persisted explicitly (Phase 15):** this exact pairing is recorded
  in the `identity_mappings` table with `mapping_method="demo-convention"` and a prominent
  disclaimer (`src/governance/identity_mapping.py`'s `DEMO_CONVENTION_DISCLAIMER`), queryable via
  `GET /patient/{id}/identity-mapping` and shown in the UI -- the limitation itself is unchanged,
  it's just no longer only documented in this file's prose. Per the user's explicit choice, no
  genuinely linked data (synthetic or otherwise) was generated to replace it.
- **Mostly resolved (Phase 16E):** Phase 16D's redesigned `app/main.py` has now been clicked
  through in a real browser -- by the user on 2026-12-14, patient-1's Summary, Timeline, AI
  insights, and Advanced tabs, all working. The Ask tab hasn't been exercised in a browser yet
  (a live question costs money); until then it's covered only by the headless `AppTest`-based
  `tests/test_app_ui.py` suite and the mocked-client API tests.
- `orchestrate_twin_for_patient()` re-runs the *entire* wearable and genomics cohort pipelines
  (LSTM training across all subjects; PLINK/SnpEff/gseapy across the whole VCF) on every call
  unless `wearable_profiles`/`genomic_profiles` are passed in from a previous run -- calling it in
  a loop for multiple patients without doing that is wasteful. `orchestrate_twins_for_cohort()`
  avoids this by construction; prefer it whenever assembling more than one patient's twin.
- `data/raw/genomics/5patients_test.vcf.gz` is a hand-crafted synthetic VCF, not real 1000 Genomes
  data -- the public FTP mirrors were unreachable when this phase was built (see Phase 3 completed
  notes above). Its 10 variants don't fall in genes covered by `pain_pathways.gmt`'s curated gene
  sets, so pathway enrichment scores are neutral (p=1.0) for every sample; this is expected given the
  placeholder data, not a pipeline bug -- swap in real 1000 Genomes data later to get non-trivial
  enrichment results.
- `data/raw/genomics_snpeff_db/GRCh37.75/` (SnpEff's annotation database) is trimmed to chr21 only,
  matching the demo VCF -- annotating a VCF with variants on any other chromosome will fail against
  this local copy until the corresponding `sequence.<chrom>.bin` is added. See README.md's Genomics
  data section.

- Docker Desktop must be running before `docker compose build`/`run` -- confirm before invoking.
- Most of the ~4 minute Docker test runtime is CPU-bound Bio_ClinicalBERT inference (one forward
  pass per matched medication/diagnosis/symptom mention -- ~1,000+ per patient for the richer
  synthetic histories), not model loading or download. If this becomes a hot path, the cheaper fix
  is cutting down redundant note-derived matches (e.g. dropping the C-CDA merge, see below) rather
  than infrastructure changes.
- Synthea's default FHIR export has no free-text notes at all; even its C-CDA export is mostly
  structured tables restating coded data, not dictated prose -- except the `DocumentReference`
  resources in this regenerated FHIR set, which do contain genuine synthetic clinical notes
  (Chief Complaint / HPI / Assessment and Plan). The C-CDA merge is still wired in and adds some
  value/diversity but is largely redundant with those; could be dropped later to cut pipeline
  runtime if it matters.
- Presidio's PHI re-scan (`src/governance/phi_check.py`) can flag benign false positives on
  already-processed note text that its own (or Phase 1's) anonymization placeholder tags
  introduced -- e.g. a literal `http://snomed.info/sct` coding-system URL getting misclassified
  as `PERSON` once a neighboring `<US_SSN>`/`<DATE_TIME>` tag changes local context (see Phase 6
  completed notes above for the confirmed root cause). This is the check correctly catching
  *something*, just not real PHI -- always check a finding's flagged snippet against the
  patient's actual known identifiers (`known_identifier_strings()`) before treating a `passed:
  False` result as a genuine leak, exactly as `tests/test_governance.py`'s third PHI check test
  does.
- **Partially resolved (Phase 13 follow-up) -- read-time only, not write-time.**
  `audit_log.source_file` embedded a real given+family name for every EMR-pipeline row, because
  Synthea names its FHIR bundle files `"{given}_{family}_{patientId}.json"` -- invisible as long
  as nothing read that column back out through the running application, until Phase 13's
  `/audit-log`/`/trace/{domain}` endpoints did. Caught by a new end-to-end test checking real API
  responses against each real patient's actual identifiers (not just governance's own internal
  PHI-check module, which only ever checked note text, never this column). Fixed via
  `src/governance/redact.py`'s `redact_source_file()`, applied at the one place both endpoints
  build their response rows from (`api/main.py::_audit_entries()`) -- see Phase 13 completed
  notes above for the full writeup.
  **Important caveat (added Phase 15, per explicit user instruction):** this redaction happens
  only at the API response boundary (read time) -- the `audit_log.source_file` column in
  `data/processed/twin.db` itself still contains the raw, name-bearing path, exactly as every
  EMR-pipeline run has always logged it (Phase 6's `log_audit_event()` call was never changed;
  see Phase 13's own writeup for why -- rewriting already-logged audit history, or Phase 1-3's
  pipeline logging calls, was deliberately out of scope). Any consumer that reads `audit_log`
  directly rather than through this API -- a database export, a backup, a report generated by
  direct SQL, a future admin tool -- would see the unredacted name. A real (non-demo) system
  handling this data should redact at write time (e.g. in `log_audit_event()` itself, or in each
  pipeline's call site, before the row is ever persisted), not rely on a read-time filter at one
  API boundary as the only safeguard. If a future pipeline/data source ever logs a `source_file`
  whose filename embeds a real identifier in some *other* shape (not a name before a UUID), this
  redaction won't catch it either -- it's a targeted fix for the one concrete pattern found, not
  a general filename-PHI scrubber.
- No cross-cutting audit-logging/institutional-boundary enforcement beyond what Phase 6 built
  (audit logging + PHI/fairness check stubs) -- "institutional boundaries" (doc: "local data
  stays within institutional boundaries; only embeddings/model updates move", e.g. federated
  learning frameworks) is still entirely unaddressed, since this demo has always run as a single
  local instance with no multi-institution data-sharing scenario to enforce boundaries between.
- The 2 hypotheses currently stored in `data/processed/twin.db`'s `hypotheses` table were
  generated from that same database's 5 digital twins, which (see the ID-space issue
  above) are an arbitrary positional pairing across three unrelated datasets, not real linked
  patients -- so these specific hypotheses are a demonstration of the mechanism, not a claim
  about any real cross-modal pattern. Regenerate once/if real linked patient data exists.
- The `.env.example` near-miss (see Phase 5 completed notes above) is resolved for this repo,
  but worth restating: never edit `.env.example` with a real value, even temporarily -- put
  real secrets only in `.env` (gitignored). If the key that appeared there was ever real and
  used elsewhere, consider rotating it in the Anthropic console regardless.
- The "ouch meter" activation score is trained against a heuristic proxy target (see Phase 2
  completed notes above), not real pain/symptom self-reports -- there aren't any in this dataset.
  Treat the score as illustrative of the architecture, not a validated pain measure.
- Event-window segmentation falls back to session start/end when a session has no tags.csv
  entries (most "Final" sessions do); only some "Midterm 1"/"Midterm 2" sessions have real
  button-press-tagged events. **Now explicitly surfaced (Phase 14):** this exact condition is
  one of `detect_missing_wearable_data()`'s flags, and the real backfill against all 5 patients
  confirmed it fires for real -- several real patients' "Final"/"Midterm 2" sessions are flagged
  as having no tagged events, queryable via `missing_data` on the wearable domain instead of
  only this paragraph.
- **Resolved (Phase 12):** this project now uses Alembic for every schema change; a populated
  SQLite table can be altered via migration (batch mode) rather than needing a manual drop-and-
  recreate. Historical note, kept for context: adding the Phase 9 `emr_summary`/`genomic_summary`/
  `wearable_summary` columns to `DigitalTwin` *did* require dropping and recreating the real
  `digital_twins`/`hypotheses` tables by hand, because `Base.metadata.create_all()` only creates
  missing tables and never `ALTER`s existing ones -- exactly the gap Phase 12 closes.
- If you have your own local `data/processed/twin.db` from before Phase 12 (i.e. not the
  project's own committed baseline, which is already stamped), it needs a one-time
  `alembic stamp head` before the app's automatic migration-on-startup will treat it correctly --
  see README.md's Schema migrations section. Running `alembic upgrade head` against it directly
  instead (without stamping first) will fail with "table already exists," since upgrade tries to
  create tables from scratch rather than recognizing they're already there with the right shape.
- Claude's tool-use output can occasionally fail schema validation even under a forced
  `tool_choice` -- observed twice while regenerating Phase 9's hypotheses (`supporting_evidence`
  returned as a single string instead of an array; `source_embedding_ids` missing entirely from
  an otherwise well-formed response). Both were correctly rejected by the existing
  `jsonschema.validate()` check (nothing invalid was ever stored) and both succeeded on a plain
  retry -- non-deterministic model output variance, not a schema or prompt bug. There's no
  automatic retry-on-validation-failure yet (`_call_claude()`'s retry/backoff only covers
  transient network/rate-limit errors, deliberately -- see reasoning.py's docstring); a caller
  hitting this today needs to notice the `jsonschema.ValidationError` and call
  `generate_hypothesis()`/`generate_and_store_hypothesis()` again by hand, same as was done here.

## Next Steps

- **Phase 16 (clinician-facing redesign + per-patient Ask): 16A-16E complete** -- see their own
  completed notes and Test Status above. Remaining:
  - **Carried over from 16B:** re-run `scripts/run_patient_qa_question_sweep.py` to completion
    (all 5 patients x all 10 questions) once the Anthropic account has credits again -- it ran
    out partway through patient-4 while verifying that phase (see Known Issues); the bug it was
    built to catch is already found and fixed, this is just finishing the verification. Not run
    again in 16C or 16D (explicit user instruction: don't run the live sweep unless asked).
  - Try the Ask tab in the browser once there's a key with credit (costs a little per
    question) -- the one tab the 2026-12-14 click-through didn't cover.
- Set `OMP_NUM_THREADS` in the Docker config (see Known Issues) so EMR pipeline runs in Docker
  aren't throttled on many-core hosts, and make the test suite use a temporary database by
  default, so running it can never change the real `twin.db`.
- First real run of `scripts/rebuild_demo_db.py` (Phase 16E) -- against a scratch
  `DATABASE_URL` first, never the real `twin.db` -- to confirm it reproduces the current
  5-patient twins end to end. `HANDOFF.md`'s from-scratch step 6 (hand-pasted Python with the
  old hard-coded ID lists) could then just point at this script.
- Grow the cohort past 5 patients (plan agreed at handoff): real 1000 Genomes data in place of
  the hand-crafted VCF, more Synthea patients, and the remaining Wearable Exam Stress subjects
  (the dataset has 10 in total). The positional pairing and subject sort no longer cap this at
  5 (Phase 16E); still to handle: `patient_id`s sort as text in a few places (`patient-10`
  before `patient-2`, display order only), `NUM_PRINCIPAL_COMPONENTS`, and tests asserting
  exactly 5.
- Swap the hand-crafted `data/raw/genomics/5patients_test.vcf.gz` for a real 1000 Genomes subset
  once a working source is found, so pathway enrichment produces non-trivial scores -- if the
  replacement covers more than chr21, `data/raw/genomics_snpeff_db/GRCh37.75/` needs the matching
  additional `sequence.<chrom>.bin` file(s) too
- A real cross-domain patient identity mapping, if/when one becomes available -- the current
  positional pairing (see Known Issues) is a demo convenience, not something to build Phase 5
  reasoning claims on top of as if it were real linked patient data
- Institutional-boundary enforcement (doc Section 7: "local data stays within institutional
  boundaries; only embeddings/model updates move", e.g. federated learning frameworks) -- not
  addressed by Phase 6's audit logging/PHI check/fairness stub, and genuinely out of scope for a
  single-instance local demo; would only become relevant if this ever ran across more than one
  institution's data
- A real bias-monitoring run once cohort size is large enough for `check_subgroup_fairness()`'s
  numbers to mean something (see Phase 6 completed notes and Known Issues -- `MIN_MEANINGFUL_GROUP_SIZE`
  is never met at 5 patients), with real outcome labels/predictions and real demographic strata
  in place of the current stub's placeholder `y_true=y_pred` and synthetic subgroup splits
- Phase 7's API is read-only -- viewing hypotheses is wired into the app now, but *triggering* a
  pipeline run or a new fusion-layer hypothesis generation still requires direct Python calls
  (`orchestrate_twins_for_cohort()`, `run_fusion_layer_for_cohort()`), not anything reachable
  through `api`/`app`. A `POST` endpoint (or an admin action in the Streamlit UI) to kick off
  either would close that gap, but needs its own thinking about request duration (the wearable/
  genomics cohort pipelines take minutes) and about not exposing `ANTHROPIC_API_KEY` usage to
  arbitrary API callers without some access control first (see below).
- **Resolved (Phase 13).** `AuditLogEntry` now has read endpoints
  (`GET /patient/{id}/audit-log`, `GET /patient/{id}/trace/{domain}`) -- the "post hoc review" the
  doc's audit-logging concern calls for no longer requires direct SQLAlchemy access to
  `data/processed/twin.db`'s `audit_log` table. Historical note, kept for context: before this
  phase, `Hypothesis` had a read endpoint (`/patient/{id}/hypotheses`, Phase 7) but the audit log
  did not.
- No authentication/access control on any API endpoint -- fine for a local single-user demo, but
  worth flagging explicitly before this is ever reachable from anywhere other than localhost/a
  trusted Docker network, since it currently serves patient-level data (synthetic, but still
  structured the way real patient data would be) to any caller that can reach port 8000.
- **Done (Phase 12).**
- **Done (Phase 13).** The query/trace layer (`GET /patient/{id}/audit-log`,
  `GET /patient/{id}/trace/{domain}`, `GET /hypothesis/{id}/sources`, `GET /patients/search`) is
  live and surfaced in the Streamlit UI (Audit Log tab, Search tab, per-domain Provenance
  expanders, resolved hypothesis sources). Authentication is still explicitly out of scope for all
  of this (documented limitation, no API keys added) -- unauthenticated read access to this data
  is only acceptable for a local/trusted-network demo, same caveat as every pre-existing endpoint.
- **Done (Phase 14).** Per-pipeline missing-data detection and flagging is live
  (`src/{emr,genomics,wearable}_pipeline/missing_data.py`, `imputed` always `False`, kept out of
  the Claude prompt by construction, verified by a dedicated test), surfaced via
  `missing_data` on every domain endpoint and a "Data quality flags" box per domain panel in the
  UI, plus a gap-injection demo on copied fixtures (`scripts/run_simulated_gap_demo.py`, never
  the real 5-patient data) displayed behind a clearly-labeled "SIMULATED GAPS - demo only" banner
  via `GET /demo/simulated-gaps` and the UI's "Simulated Gaps Demo" tab.
- **Done (Phase 15).** The persisted, append-only, audit-logged identity-mapping table
  (`IdentityMapping`: `patient_id`/`emr_patient_id`/`wearable_subject_id`/`genomic_sample_id`/
  `mapping_method`/`mapped_by`/`mapped_at`) is live, seeded with the current pairing under
  `mapping_method="demo-convention"`, surfaced via `GET /patient/{id}/identity-mapping` and a
  prominent UI disclaimer banner. Per the user's explicit choice: no linked synthetic data was
  generated -- that option (from Phase 13's original framing) was declined outright, not
  deferred. If the user ever wants genuinely linked data later, that's a fresh decision to make
  then, not something implied by this phase.
- Next up, per the plan agreed with the user (phase order: Alembic, query/trace layer,
  missing-data, identity-mapping table -- all four done -- then a real-1000-Genomes-data
  attempt, then run-from-the-app actions): an attempt at real 1000 Genomes data for 5 samples
  via EBI/NCBI/AWS mirrors and `bcftools` region queries, strictly validating file type before
  ever treating a download as a VCF, with the current hand-crafted VCF kept as a clearly labeled
  fallback if every real source fails; and run-from-the-app POST endpoints (pipeline run / twin
  assembly / hypothesis generation as background jobs with a status endpoint) gated behind an
  `ENABLE_RUN_ACTIONS` env flag, off by default, bound to localhost only, with every run
  audit-logged.
- A real system handling this data should redact PHI-adjacent content (e.g. `audit_log.
  source_file`'s raw filename) at write time, not only at the API response boundary the way
  Phase 13's `redact_source_file()` currently does -- see the strengthened Known Issues entry
  above (added Phase 15, per explicit user instruction) for the full caveat.
- Consider adding retry-on-schema-violation to `generate_hypothesis()` (distinct from
  `_call_claude()`'s existing transient-network retry) -- Phase 9 hit two one-off Claude tool-call
  formatting misses that both succeeded on a plain retry (see Known Issues); an automatic bounded
  retry specifically for `jsonschema.ValidationError` would remove the need to notice and re-run
  by hand.
- Consider trimming very long per-patient diagnosis/medication lists in `formatting.py` before
  they reach the prompt (e.g. patient-1 alone has 30 diagnoses) -- not confirmed as the cause of
  Phase 9's two formatting misses, but shorter, more focused prompts are generally cheaper and
  less likely to strain structured output regardless.
- The database baked into the image (Phase 10) is a point-in-time snapshot, not a live sync --
  if the demo data is ever regenerated (real 1000 Genomes VCF, a real patient-identity mapping,
  etc.), the image needs a fresh `docker compose build` to pick up the new
  `data/processed/twin.db`; nothing currently automates that refresh. On Render (Phase 11) the
  same applies: a fresh deploy is needed to pick up a rebuilt image with newer baked-in data,
  and Render's own filesystem for each service is ephemeral by default (no disk configured), so
  anything written after the container starts (a real "regenerate hypotheses" trigger, if one
  gets built per an earlier Next Steps item) wouldn't persist across restarts/redeploys there
  either without adding a Render persistent disk -- not configured, since it wasn't asked for.
- `render.yaml` (Phase 11) has only been verified locally (YAML validity against Render's
  documented schema, plus the actual Streamlit-app/bare-hostport interaction proven end-to-end
  against a local API) -- not yet deployed to a real Render account. Worth an actual first
  deploy to confirm the Blueprint is accepted as-is and both services come up healthy together.
