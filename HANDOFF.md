# Handoff

This file is for whoever is picking this project up on a fresh fork/clone (currently: Hari).
It does not duplicate README.md's day-to-day usage docs -- it covers exactly what a fresh git
clone is *missing*, where to get it, and the manual steps that aren't already a runnable command
in README.md. Read README.md first for how the app and its pipelines actually work; read this
file for how to get from "just cloned" to "running with real data."

No API keys, secrets, or `.env` are included anywhere in this repo or in the handoff bundle
described below -- you must create your own `.env` (see "Setting up `.env`" below).

## The two paths

- **Fast path (recommended):** get `handoff_bundle.zip` from whoever is handing this off to you
  (it is *not* in git -- see "The handoff bundle" below), unzip it into place, add your own
  `.env`, and run `docker compose up --build`. Minutes, not hours. Skip straight to "Fast path"
  below.
- **From-scratch path:** rebuild every raw input yourself (new Synthea patients, a fresh
  PhysioNet download, your own SnpEff database). Slower, and only worth it if you want to
  regenerate the underlying data rather than reuse what's already been built. See "From-scratch
  build steps" below.

Both paths end at the same place: a `data/processed/twin.db` with 5 patients' assembled digital
twins, ready for the API/UI to serve.

## What's gitignored but required (not in a fresh git clone/fork)

A plain `git clone`/fork of this repo already includes the small committed data (`data/raw/emr/`,
`data/raw/emr_notes/`, `data/raw/emr_metadata/`, `data/raw/genomics/5patients_test.vcf.gz`) --
nothing to do for those. Everything below is gitignored (too large, or build output) and is
**not** in the repo at all:

| Path | What it is | Size | Where it came from |
|---|---|---|---|
| `data/processed/twin.db` | The populated SQLite database: all 5 patients' digital twins (all versions), both fusion-layer hypotheses, the full audit log, identity mappings, and persisted clinical evidence (conditions/medications/notes) for Ask/Timeline. This is the single most important file -- with it in place, the app runs immediately with real data. | 2.4 MB | Built locally by running this project's own pipelines (`orchestrate_twins_for_cohort()`, `run_fusion_layer_for_cohort()`, `scripts/seed_identity_mappings.py`) against the raw inputs below. |
| `data/raw/wearable/` | Wearable Exam Stress Dataset raw sensor exports (Empatica E4: ACC/BVP/EDA/HR/IBI/TEMP/tags CSVs), 5 subjects (S1-S5) x 3 sessions (Final, Midterm 1, Midterm 2). | 165 MB | Public dataset, downloaded from PhysioNet. |
| `data/raw/genomics_snpeff_db/GRCh37.75/` | SnpEff's GRCh37.75 variant-annotation database, trimmed to chromosome 21 only (this project's VCF only covers chr21). 4 files: `snpEffectPredictor.bin`, `cytoBand.txt.gz`, `pwms.bin`, `sequence.21.bin`. | 106 MB | SnpEff's own public database download (`snpEff download GRCh37.75`), then trimmed to just the chr21 files. |
| `data/processed/chroma_db/` | The chromadb vector store of every twin's three domain embeddings, keyed by `embedding_id()`. **Not required to browse the app or the existing hypotheses** -- it's only read during hypothesis *generation* (`run_fusion_layer_for_cohort()`'s clustering/similarity step). Included anyway so you don't have to rebuild it if you want to regenerate hypotheses later. | 628 KB | Built locally by `run_fusion_layer_for_cohort()`. |
| `data/processed/simulated_gap_demo.json` | Precomputed result of the gap-injection demo (Advanced tab > Simulated Gaps Demo). Without it, that tab shows a "hasn't been run yet" message instead of 404ing -- harmless either way. | 4 KB | Generated locally by `scripts/run_simulated_gap_demo.py`. |

**Deliberately not included:** `data/processed/genomics/` (PLINK/SnpEff intermediate output --
bed/bim/fam, `.assoc`, `.eigenvec`, annotated VCF). This is regenerated from scratch on every
genomics pipeline run and some of its files embed absolute paths from the machine that ran it --
shipping it would be actively misleading, not helpful. If the genomics pipeline ever needs to run
again, it recreates this directory itself; nothing to seed.

**Never included, anywhere:** `.env`, any `ANTHROPIC_API_KEY`, any other credential. These are
excluded by design (see "The handoff bundle" below) -- you create your own.

## The handoff bundle

`handoff_bundle.zip` (built by `scripts/build_handoff_bundle.py`, not committed to git -- see
`.gitignore`) contains exactly the four gitignored items above (`twin.db`, `wearable/`,
`genomics_snpeff_db/`, `chroma_db/`, `simulated_gap_demo.json`) and nothing else. The script uses
an explicit allowlist of those paths rather than "everything git doesn't track" specifically so a
stray `.env` or similar can never end up in it by accident; it also refuses to build the archive
if anything that looks like an API key turns up in the small text/JSON files it does include.

To build it (whoever is handing off runs this):

```bash
python scripts/build_handoff_bundle.py
```

This writes `handoff_bundle.zip` at the repo root, plus `handoff_bundle.zip.sha256` beside it (a
checksum of the whole archive, to confirm the transfer wasn't corrupted) and a
`handoff_checksums.sha256` manifest *inside* the zip (one checksum per file, to confirm each file
extracted correctly). Send both the `.zip` and `.sha256` file to Hari through whatever channel you
already use for large files (this project doesn't attach one) -- not through git.

### Fast path: unpacking it

1. Verify the transfer, then unzip into place from the repo root:
   ```bash
   shasum -a 256 -c handoff_bundle.zip.sha256   # confirms the zip itself arrived intact
   unzip handoff_bundle.zip -d .
   shasum -a 256 -c handoff_checksums.sha256    # confirms every extracted file is correct
   ```
   (Run the second check from inside the repo root -- the manifest's paths are relative to it.)
2. Confirm the pieces landed where expected:
   ```bash
   ls data/processed/twin.db data/processed/chroma_db data/processed/simulated_gap_demo.json
   ls data/raw/wearable/S1 data/raw/genomics_snpeff_db/GRCh37.75
   ```
3. Set up `.env` (next section).
4. `docker compose up --build` (see README.md's Quick Start). The UI at
   `http://localhost:8501` should immediately show 5 patients with real data -- Summary,
   Timeline, and AI insights all work with no further setup.

## Setting up `.env`

```bash
cp .env.example .env
```

Then fill in:

- `ANTHROPIC_API_KEY` -- **your own** Anthropic API key, not the previous owner's (never shared,
  never committed; `.env` is gitignored and was never in the handoff bundle either). Get one at
  <https://console.anthropic.com>.
- `DATABASE_URL` -- leave blank to use the bundled `data/processed/twin.db` as-is (recommended for
  the fast path). Only set this if you're pointing at a different database (e.g. Postgres -- see
  README.md's "Migrating to PostgreSQL later").

**Having a key is not enough by itself** -- the Anthropic account behind that key also needs an
available credit balance. Check that at <https://console.anthropic.com> under Plans & Billing. If
the balance is too low, Ask requests fail with a real Claude billing error
(`anthropic.BadRequestError: Your credit balance is too low...`), which currently surfaces as a
plain `500` from the API (not yet mapped to a cleaner message -- see "Known limitations" below).

### What works without a key (or with a key but no credit)

- **Everything that only reads already-stored data**: the Summary, Timeline, and AI insights
  tabs, and the whole Advanced tab (Technical Detail, Audit Log, Search, Simulated Gaps Demo).
  None of these call Claude -- they read `data/processed/twin.db` directly.
- **The Ask tab** needs a working key with available credit -- it is the one feature in this
  project that calls Claude live, on every request. Without a key: `503`. With a key, no
  credit: `500` (see above). With a key and credit: works normally.
- **Regenerating hypotheses** (`run_fusion_layer_for_cohort()`, step 6 of "From-scratch build
  steps" below) also needs a working key with credit -- the 2 hypotheses already in the shipped
  `twin.db` were generated once; you only need to redo this if you want new ones.

## From-scratch build steps

Only needed if you want to regenerate the underlying raw data yourself (new synthetic patients,
a fresh PhysioNet download, your own SnpEff database) rather than reuse what's in the handoff
bundle. Every step below that's already a runnable command in README.md is just referenced, not
repeated; the steps marked **(manual, not in README)** are the ones this handoff is actually for.

### 1. Prerequisites

- Python 3.12, Docker (see README.md's "Local development setup")
- PLINK (`plink1.9`) and SnpEff -- already installed in the Docker image
  (`docker/Dockerfile`); install both locally too if running the genomics pipeline outside
  Docker (see README.md's "Genomics data" section for exactly how they're resolved)
- **Java 17** -- only needed if regenerating Synthea patients (step 2); not needed for anything
  else in this project

### 2. Regenerate Synthea patients **(manual, not in README)** -- optional

Only do this if you want brand-new synthetic patients. The 5 patients already committed at
`data/raw/emr/`, `data/raw/emr_notes/`, and `data/raw/emr_metadata/` are themselves just the
output of this exact process -- nothing to redo unless you specifically want a different cohort.

1. Install a JDK 17 and confirm it's active (`java -version`).
2. Clone and build Synthea:
   ```bash
   git clone https://github.com/synthetichealth/synthea.git
   cd synthea
   ./gradlew build -x test
   ```
3. Generate 5 patients with **both** FHIR and C-CDA export from the **same run** -- FHIR and
   C-CDA must come from one run, not two separate ones, or the patient UUIDs in each format
   won't match each other:
   ```bash
   ./run_synthea -p 5 --exporter.fhir.export=true --exporter.ccda.export=true \
       --exporter.fhir.transaction_bundle=true
   ```
4. Copy the output into this project, replacing the committed files:
   - `output/fhir/*.json` -> `data/raw/emr/`
   - `output/ccda/*.xml` -> `data/raw/emr_notes/`
   - `output/metadata/hospitalInformation*.json` and `practitionerInformation*.json` ->
     `data/raw/emr_metadata/`
5. Re-run `scripts/seed_identity_mappings.py` (step 5 below) afterward -- it discovers EMR
   patient IDs fresh from `data/raw/emr/`, so a new cohort needs a new mapping.

### 3. Wearable data -- PhysioNet download **(manual, not in README)**

See README.md's "Wearable data" section for the expected final layout
(`data/raw/wearable/<subject>/<session>/`). The part README.md doesn't spell out:

1. Download the Wearable Exam Stress Dataset from PhysioNet (free registration may be
   required on their site).
2. Unzip the top-level download. PhysioNet's distribution for this dataset wraps the actual
   per-subject session data inside a **nested zip** one level down -- after unzipping the
   outer archive, check whether `S1`..`S5` already appear as folders; if instead you see another
   `.zip`, unzip that one too:
   ```bash
   unzip <outer-download>.zip -d wearable_download
   find wearable_download -name "*.zip" -exec unzip -o {} -d wearable_download \;
   ```
3. Move each subject's session folders so the final layout matches exactly
   `data/raw/wearable/<subject>/<session>/` (e.g. `data/raw/wearable/S1/Final/`,
   `data/raw/wearable/S1/Midterm 1/`, etc.), filenames unchanged from the distribution.

### 4. Genomics data

The committed `data/raw/genomics/5patients_test.vcf.gz` is a small, **hand-crafted** VCF (10
variants, chr21 only, synthetic genotypes for 5 sample columns) -- not a real 1000 Genomes
download; the public mirrors were unreachable when this was originally built (see PROGRESS.md's
Phase 3 notes). It's already in git -- nothing to do unless you have a real VCF to swap in at
that same path (see README.md's "Genomics data" section for the exact format requirements).

### 5. SnpEff database **(manual, not in README beyond the two options already listed there)**

Needed regardless of whether you keep the hand-crafted VCF or swap in a real one. See README.md's
"Genomics data" section for the two ways to obtain `data/raw/genomics_snpeff_db/GRCh37.75/`
(`snpEff download GRCh37.75` with network access, or copying the 4 required files from an
existing SnpEff 5.x GRCh37.75 install). If you're using the handoff bundle instead, this is
already done for you.

### 6. Run the pipelines, assemble twins, seed identity mappings, generate hypotheses

All of this is Python called directly, not a CLI the README documents end-to-end -- the exact
calls:

```bash
source .venv/bin/activate
python <<'EOF'
from src.db.session import SessionLocal
from src.digital_twin.orchestrate import orchestrate_twins_for_cohort
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle

# Same positional pairing scripts/seed_identity_mappings.py uses -- EMR patients discovered
# fresh from data/raw/emr/, paired in order with these wearable/genomic IDs. This is an
# explicit, arbitrary demo convention, not a real identity link -- see README.md's
# "Identity mapping" section.
emr_patient_ids = [load_patient_bundle(p, "emr-v0.1.0").patient_id for p in discover_patient_bundles("data/raw/emr")]
wearable_ids = ["S1", "S2", "S3", "S4", "S5"]
genomic_ids = ["HG00096", "HG00097", "HG00099", "HG00100", "HG00101"]
id_mappings = [
    {"patient_id": f"patient-{i+1}", "emr_patient_id": emr, "wearable_subject_id": w, "genomic_sample_id": g}
    for i, (emr, w, g) in enumerate(zip(emr_patient_ids, wearable_ids, genomic_ids))
]

db = SessionLocal()
twins = orchestrate_twins_for_cohort(db, id_mappings)
print(f"Assembled {len(twins)} twins.")
db.close()
EOF

python scripts/seed_identity_mappings.py
```

Then, **with `ANTHROPIC_API_KEY` set and credit available** (see "Setting up `.env`" above),
generate hypotheses:

```bash
python <<'EOF'
from src.db.session import SessionLocal
from src.digital_twin.retrieval import get_twin, list_patient_ids
from src.fusion_layer.pipeline import run_fusion_layer_for_cohort
from src.fusion_layer.reasoning import get_anthropic_client
from src.fusion_layer.vector_store import get_chroma_client

db = SessionLocal()
twins = [get_twin(db, pid) for pid in list_patient_ids(db)]
hypotheses = run_fusion_layer_for_cohort(db, get_chroma_client(), get_anthropic_client(), twins)
print(f"Generated {len(hypotheses)} hypotheses.")
db.close()
EOF
```

Optionally, regenerate the Simulated Gaps Demo data and (for an existing database) the Alembic
version stamp:

```bash
python scripts/run_simulated_gap_demo.py
```

### 7. Alembic

A brand-new, empty database gets every table created automatically the first time the API
starts (`api/main.py`'s `lifespan` calls `alembic upgrade head` on startup) -- no separate step
needed. This only matters by hand if you're working with the database directly outside the app:

```bash
alembic upgrade head     # bring any database to the current schema
alembic current          # check what revision a database is stamped at
```

**For the `twin.db` shipped in the handoff bundle: this has already been checked, and it does
not need `alembic upgrade head`.** It is stamped at `c07eb8be84dc`, which is the current head
revision defined by this codebase (confirmed by running `alembic heads` and comparing). The API
will still call `alembic upgrade head` on every startup regardless (that's unconditional,
existing behavior) -- against an already-current database that's a safe no-op, not a second
migration.

## Known limitations

Summarized here; see README.md's "Known limitations and open work" section and PROGRESS.md's
"Known Issues / Blockers" for the full detail on each:

- No authentication on any endpoint -- fine for a local, single-user demo only.
- Ask costs real money per call and the account behind `ANTHROPIC_API_KEY` needs available
  credit; a billing error currently surfaces as a plain `500`, not a clean message.
- The EMR, wearable, and genomics datasets are three independent public datasets with disjoint
  patient identities -- the patient-1..5 pairing used throughout is an explicit, arbitrary demo
  convention (`mapping_method="demo-convention"`), never a claim that these are the same real
  person.
- The genomics pipeline runs against a small, hand-crafted placeholder VCF, not real 1000
  Genomes data.
- Missing-data detection only flags gaps -- it never fills one in (`imputed` is always `false`).
- The fairness-check stub is not a validated bias finding (5 patients is too small a cohort for
  any subgroup statistic to mean anything).
- Everything here is retrospective and advisory-only by design -- it does not perform or support
  real-time clinical decision-making.
