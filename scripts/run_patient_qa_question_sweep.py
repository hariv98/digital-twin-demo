"""Manual, live verification for src/patient_qa/ (never part of the automated pytest suite,
which mocks the Claude client throughout -- see tests/test_patient_qa.py and the "Also verified
live against the real Claude API" convention this project has followed since Phase 5): asks
each of 10 example questions about each of the 5 real patients in data/processed/twin.db, using
the real Anthropic API, and confirms every single answer is either properly grounded
(found=True, with at least one real citation) or the exact fixed "couldn't find" message --
never anything else, and never raises UngroundedAnswerError.

Requires a real ANTHROPIC_API_KEY in .env. Costs real API calls (5 patients x 10 questions, each
up to a few tool-use turns) -- run deliberately, not in CI.

Run manually from the project root, with the project's .venv active:
    python scripts/run_patient_qa_question_sweep.py
"""

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.session import SessionLocal
from src.digital_twin.retrieval import list_patient_ids
from src.fusion_layer.reasoning import get_anthropic_client
from src.patient_qa.reasoning import CANNOT_FIND_MESSAGE, UngroundedAnswerError, answer_patient_question

EXAMPLE_QUESTIONS = [
    "What conditions does this patient have?",
    "What medications are they on?",
    "When did they start asthma?",
    "What symptoms has this patient reported?",
    "What was their most recent lab result?",
    "What does their wearable data show?",
    "What does their genetic data show?",
    "Are there any gaps in this patient's data?",
    "Has this patient been diagnosed with diabetes?",
    "What is this patient's sex and approximate age?",
]


def main() -> None:
    client = get_anthropic_client()
    db = SessionLocal()
    try:
        patient_ids = list_patient_ids(db)
        if not patient_ids:
            print("No patients found in data/processed/twin.db -- nothing to sweep.")
            return

        total = 0
        grounded = 0
        not_found = 0
        rejected = 0

        for patient_id in patient_ids:
            print(f"\n=== {patient_id} ===")
            for question in EXAMPLE_QUESTIONS:
                total += 1
                try:
                    result = answer_patient_question(client, db, patient_id, question)
                except UngroundedAnswerError as exc:
                    rejected += 1
                    print(f"  [REJECTED] {question!r} -> {exc}")
                    continue

                if result["found"]:
                    grounded += 1
                    print(f"  [GROUNDED] {question!r} -> {result['answer'][:80]!r} ({len(result['citations'])} citation(s))")
                else:
                    not_found += 1
                    assert result["answer"] == CANNOT_FIND_MESSAGE
                    print(f"  [NOT FOUND] {question!r}")

        print(f"\nTotal: {total}  Grounded: {grounded}  Not found: {not_found}  Rejected (bug): {rejected}")
        if rejected:
            print("WARNING: at least one answer was rejected as ungrounded -- investigate before trusting this feature.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
