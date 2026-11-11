"""Streamlit demo UI: a doctor-facing view over the digital twin store and the fusion layer's
generated hypotheses. Talks to the FastAPI backend (api/) over HTTP -- never imports src/
pipeline code or queries the database directly -- so this UI only ever sees what the API
actually serves, the same contract any other client of the API would have.

Retrospective, advisory-only research tool. Not for real-time clinical decision-making.
"""

import os

import requests
import streamlit as st


def _resolve_api_base_url() -> str:
    """API_BASE_URL is a full URL locally and in docker-compose.yml (e.g.
    "http://app:8000"). On Render, the equivalent env var is instead set via a
    `fromService`/`property: hostport` reference (render.yaml), which returns a bare
    "host:port" with no scheme -- add one so both conventions work unchanged."""
    value = os.environ.get("API_BASE_URL", "http://localhost:8000")
    if not value.startswith(("http://", "https://")):
        value = f"http://{value}"
    return value


API_BASE_URL = _resolve_api_base_url()

st.set_page_config(page_title="Digital Twin Demo", layout="wide")
st.title("Digital Twin Demo")
st.caption(
    "Retrospective, advisory-only research tool -- for hypothesis generation and cohort "
    "review, not real-time clinical decision-making."
)


def _get(path: str) -> dict | None:
    """GETs `path` from the API. Returns None for a 404 (a valid, expected "nothing here yet"
    response for this demo's endpoints), raises for anything else."""
    response = requests.get(f"{API_BASE_URL}{path}", timeout=10)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30)
def fetch_patient_ids() -> list[str]:
    return _get("/patients")["patient_ids"]


try:
    patient_ids = fetch_patient_ids()
except requests.RequestException as exc:
    st.error(f"Could not reach the API at {API_BASE_URL}: {exc}")
    st.stop()

if not patient_ids:
    st.warning("No digital twins found yet -- run the Phase 1-4 pipelines first.")
    st.stop()

patient_id = st.selectbox("Select a patient", patient_ids)

twin_view, hypotheses_view, audit_view, search_view, gap_demo_view = st.tabs(
    ["Digital Twin", "Hypotheses", "Audit Log", "Search", "Simulated Gaps Demo"]
)


def _render_emr_summary(summary: dict) -> None:
    any_shown = False
    for key, title in (("diagnoses", "Diagnoses"), ("medications", "Medications"), ("symptoms", "Symptoms")):
        values = summary.get(key) or []
        if values:
            st.markdown(f"**{title}:** {', '.join(values)}")
            any_shown = True
    if not any_shown:
        st.caption("No extracted diagnoses, medications, or symptoms.")


def _render_genomic_summary(summary: dict) -> None:
    pathway_scores = summary.get("pathway_scores") or {}
    elevated = sorted(((n, s) for n, s in pathway_scores.items() if s), key=lambda kv: -abs(kv[1]))
    if elevated:
        st.markdown("**Elevated pathways:**")
        for name, score in elevated:
            st.markdown(f"- {name}: {score:+.2f}")
    else:
        st.caption("No elevated genomic pathway signal.")


def _render_wearable_summary(summary: dict) -> None:
    interpretation = summary.get("interpretation", "No wearable activation data available.")
    mean_score = summary.get("mean_activation_score")
    st.markdown(f"**{interpretation.capitalize()}**")
    if mean_score is not None:
        st.caption(f"mean activation score: {mean_score:.2f} across {summary.get('num_windows', 0)} windows")


_SUMMARY_RENDERERS = {
    "emr": _render_emr_summary,
    "genomic": _render_genomic_summary,
    "wearable": _render_wearable_summary,
}


def _render_audit_rows(rows: list[dict]) -> None:
    if not rows:
        st.caption("No audit log entries found for this pipeline run.")
        return
    for row in rows:
        st.markdown(f"- **{row['action']}** -- {row['timestamp_relative']} (`{row['pipeline_version']}`)")
        if row.get("source_file"):
            st.caption(f"source file: `{row['source_file']}`")


def _render_domain(domain_key: str, label: str, domain: dict) -> None:
    """Plain-language clinical summary as the primary view; the raw embedding vector (what
    actually feeds clustering/similarity search) and this domain's provenance trail each tucked
    into their own expander for anyone who wants more than the interpretation."""
    st.markdown(f"**{label}**")
    st.caption(f"pipeline_version: `{domain['pipeline_version']}`")
    _SUMMARY_RENDERERS[domain_key](domain.get("summary") or {})

    missing_data = domain.get("missing_data")
    if missing_data and missing_data.get("flagged"):
        with st.container(border=True):
            st.markdown("⚠️ **Data quality flags**")
            for item in missing_data["missing"]:
                st.markdown(f"- {item}")
            st.caption("Flag only -- nothing here is filled in or estimated.")

    with st.expander("Provenance (where this domain's data came from)"):
        source_id = domain.get("source_id")
        if source_id:
            st.caption(
                f"source dataset ID: `{source_id}` -- a demo-convention pairing across three "
                "unrelated public datasets, not a claim that this is the same real person "
                "across EMR/genomic/wearable sources."
            )
            trace = _get(f"/patient/{patient_id}/trace/{domain_key}")
            _render_audit_rows((trace or {}).get("audit_log", []))
        else:
            st.caption("No source dataset ID recorded for this domain.")

    with st.expander("Technical detail (raw embedding vector)"):
        st.caption(f"dimension: {len(domain['embedding'])}")
        st.line_chart(domain["embedding"])


with twin_view:
    twin = _get(f"/patient/{patient_id}/full-twin")
    if twin is None:
        st.info(f"No digital twin has been assembled for {patient_id} yet.")
    else:
        st.subheader(f"{patient_id} -- twin version {twin['version']}")
        st.caption(f"Assembled {twin['created_at_relative']}")

        identity_mapping = _get(f"/patient/{patient_id}/identity-mapping")
        if identity_mapping is not None:
            st.warning(
                f"⚠️ **Identity mapping: `{identity_mapping['mapping_method']}`** "
                f"(recorded {identity_mapping['mapped_at_relative']})\n\n"
                f"{identity_mapping['disclaimer']}"
            )

        all_tab, emr_tab, genomic_tab, wearable_tab = st.tabs(
            ["All domains", "EMR only", "Genomic only", "Wearable only"]
        )
        with all_tab:
            col1, col2, col3 = st.columns(3)
            with col1:
                _render_domain("emr", "EMR / Clinical Summary", twin["emr"])
            with col2:
                _render_domain("genomic", "Genomic Pathway Profile", twin["genomic"])
            with col3:
                _render_domain("wearable", "Wearable Physiological Profile", twin["wearable"])
        with emr_tab:
            _render_domain("emr", "EMR / Clinical Summary", twin["emr"])
        with genomic_tab:
            _render_domain("genomic", "Genomic Pathway Profile", twin["genomic"])
        with wearable_tab:
            _render_domain("wearable", "Wearable Physiological Profile", twin["wearable"])

def _render_hypothesis_sources(hypothesis_id: int, selected_patient_id: str) -> None:
    """Resolves source_embedding_ids into the real domain data each one names, rather than
    leaving the reader to decode opaque "patient-1:v1:emr"-style strings themselves.

    A cluster-level hypothesis can legitimately cite other cohort members' embeddings too
    (architecture doc Section 4.2 -- a hypothesis describes a subgroup, not one person), so this
    can't just hide those citations without breaking the traceability guarantee this endpoint
    exists for. Instead: full clinical detail (diagnoses/medications/pathway scores/activation
    data) is shown only for the currently selected patient; every other cited patient still gets
    its identifying citation line (which patient, which domain, which twin version -- the actual
    traceability reference), just never its structured summary content, so selecting one patient
    never surfaces another patient's clinical data on this page."""
    sources = _get(f"/hypothesis/{hypothesis_id}/sources")
    if sources is None:
        st.caption("Could not resolve this hypothesis's sources.")
        return

    for source in sources["sources"]:
        st.markdown(
            f"- **{source['domain']}** -- patient `{source['patient_id']}` "
            f"(twin v{source['version']}, `{source['pipeline_version']}`)"
        )
        if source["patient_id"] == selected_patient_id:
            summary = source.get("summary") or {}
            if summary:
                st.caption(str(summary))
        else:
            st.caption(
                "(another cohort member cited by this cluster-level hypothesis -- select that "
                "patient to see their own data)"
            )

    if sources["unresolved"]:
        st.warning(
            "The following cited sources could not be resolved against stored data -- this "
            "should never happen, since every hypothesis is checked against its real candidate "
            "embeddings before storage:\n" + "\n".join(sources["unresolved"])
        )


with hypotheses_view:
    data = _get(f"/patient/{patient_id}/hypotheses")
    hypotheses = (data or {}).get("hypotheses", [])

    if not hypotheses:
        st.info(f"No hypotheses have been generated for {patient_id} yet.")

    for hypothesis in hypotheses:
        with st.container(border=True):
            st.markdown(f"#### {hypothesis['subgroup_trait']}")
            st.caption(
                f"confidence: {hypothesis['confidence']:.2f} -- model: {hypothesis['model']} "
                f"-- generated {hypothesis['created_at_relative']}"
            )

            st.markdown("**Supporting evidence**")
            for evidence in hypothesis["supporting_evidence"]:
                st.markdown(f"- {evidence}")

            st.markdown("**Sources (traceability)**")
            _render_hypothesis_sources(hypothesis["id"], patient_id)

with audit_view:
    st.caption(
        "Every pipeline run and twin assembly that contributed to this patient's record, most "
        "recent first -- the post hoc review trail."
    )
    audit_data = _get(f"/patient/{patient_id}/audit-log")
    audit_rows = (audit_data or {}).get("audit_log", [])

    if not audit_rows:
        st.info(f"No audit log entries found for {patient_id} yet.")
    else:
        st.dataframe(
            [
                {
                    "when": row["timestamp_relative"],
                    "pipeline_stage": row["pipeline_stage"],
                    "action": row["action"],
                    "pipeline_version": row["pipeline_version"],
                    "source_file": row["source_file"],
                }
                for row in audit_rows
            ],
            width="stretch",
            hide_index=True,
        )

with search_view:
    st.caption(
        "A narrow, whitelisted search across every stored patient's latest twin -- not a "
        "general query tool."
    )

    _SEARCH_FIELDS = {
        "emr": {"diagnoses": "text", "medications": "text", "symptoms": "text"},
        "wearable": {
            "interpretation": "text",
            "mean_activation_score": "number",
            "max_activation_score": "number",
            "num_windows": "number",
        },
        "genomic": {"pathway_scores": "keyed_number"},
    }

    search_domain = st.selectbox("Domain", list(_SEARCH_FIELDS), key="search_domain")
    search_field = st.selectbox("Field", list(_SEARCH_FIELDS[search_domain]), key="search_field")
    field_kind = _SEARCH_FIELDS[search_domain][search_field]

    params: dict = {"domain": search_domain, "field": search_field}

    if field_kind == "text":
        contains = st.text_input("Contains")
        if contains:
            params["contains"] = contains
    elif field_kind == "number":
        col_min, col_max = st.columns(2)
        min_value = col_min.number_input("Min value", value=None, step=0.1, format="%.2f")
        max_value = col_max.number_input("Max value", value=None, step=0.1, format="%.2f")
        if min_value is not None:
            params["min_value"] = min_value
        if max_value is not None:
            params["max_value"] = max_value
    else:  # keyed_number -- genomic pathway_scores
        key = st.text_input("Pathway name")
        col_min, col_max = st.columns(2)
        min_value = col_min.number_input("Min value", value=None, step=0.1, format="%.2f")
        max_value = col_max.number_input("Max value", value=None, step=0.1, format="%.2f")
        if key:
            params["key"] = key
        if min_value is not None:
            params["min_value"] = min_value
        if max_value is not None:
            params["max_value"] = max_value

    if st.button("Search"):
        if len(params) <= 2:
            st.warning("Enter at least one search condition above.")
        else:
            response = requests.get(f"{API_BASE_URL}/patients/search", params=params, timeout=10)
            if response.status_code == 400:
                st.error(response.json().get("detail", "Invalid search."))
            else:
                response.raise_for_status()
                matches = response.json()["matches"]
                if not matches:
                    st.info("No matches.")
                else:
                    st.dataframe(matches, width="stretch", hide_index=True)

with gap_demo_view:
    st.markdown("## 🚧 SIMULATED GAPS -- demo only")
    st.caption(
        "Not a real patient's missing data. This is the precomputed result of "
        "scripts/run_simulated_gap_demo.py: each pipeline's missing-data detector run against a "
        "deliberately corrupted *copy* of one real patient's/subject's/sample's fixture data -- "
        "never against the real 5-patient database -- just to show each detector actually fires "
        "on a real gap."
    )
    demo = _get("/demo/simulated-gaps")
    if demo is None:
        st.info(
            "Demo hasn't been run yet. From the project root: "
            "`python scripts/run_simulated_gap_demo.py`."
        )
    else:
        st.error(f"🚧 {demo['label']} 🚧")
        st.caption(f"Generated {demo['generated_at']}")
        for domain, result in demo["domains"].items():
            with st.container(border=True):
                st.markdown(f"**{domain}** -- injected gap: {result['injected_gap']}")
                missing_data = result["missing_data"]
                st.markdown(f"flagged: `{missing_data['flagged']}`, imputed: `{missing_data['imputed']}`")
                for item in missing_data["missing"]:
                    st.markdown(f"- {item}")
