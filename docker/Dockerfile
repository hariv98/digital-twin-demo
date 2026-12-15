FROM python:3.11-slim

WORKDIR /app

# PLINK 1.9 and SnpEff (genomics_pipeline) -- SnpEff pulls in default-jre-headless as a dependency.
# The GRCh37.75 SnpEff genome database itself is NOT fetched here (its usual source,
# snpeff.blob.core.windows.net, is unreachable in this project's dev/build environment); it's
# supplied at runtime via the same ./data:/app/data volume mount as the rest of data/raw/, see
# README.md's "Genomics data" section and src/genomics_pipeline/config.py's SNPEFF_DATA_DIR.
RUN apt-get update \
    && apt-get install -y --no-install-recommends plink1.9 snpeff default-jre-headless \
    && rm -rf /var/lib/apt/lists/*
ENV PLINK_BIN=/usr/bin/plink1.9
ENV SNPEFF_BIN=/usr/bin/snpEff

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download en_core_web_lg
# Pre-fetch and cache Bio_ClinicalBERT into the image so containers don't re-download it on
# every run. Kept before COPY . . (and the model name kept as a literal, matching
# src/emr_pipeline/nlp_extraction.py's MODEL_NAME) so this layer only invalidates on a
# requirements.txt change, not on every source edit.
RUN python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('emilyalsentzer/Bio_ClinicalBERT'); AutoModel.from_pretrained('emilyalsentzer/Bio_ClinicalBERT')"

# Includes data/processed/twin.db -- the pre-populated demo database (5 patients, their
# digital twins, and the fusion layer's generated hypotheses) -- via the .dockerignore
# exception carved out of its otherwise-blanket data/processed/*.db exclusion. Baking it in
# means the demo has real data to show immediately on a host with no persistent volume
# mounted, without needing to re-run any pipeline first. docker-compose.yml's
# ./data:/app/data volume mount still takes precedence for local dev (so this baked-in copy
# is what a plain `docker run` with no volume falls back to, not what overrides local runs).
COPY . .

ENV PYTHONPATH=/app
# Cap PyTorch/OpenMP threads. Left unset, torch starts one thread per CPU Docker reports, and on
# many-core hosts those threads mostly contend with each other: on a 22-CPU Docker Desktop VM a
# Bio_ClinicalBERT forward pass took 2.3 s at 22 threads vs. 0.054 s at 8 (see PROGRESS.md,
# Phase 16E). Override per run with `-e OMP_NUM_THREADS=...` if needed.
ENV OMP_NUM_THREADS=8

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
