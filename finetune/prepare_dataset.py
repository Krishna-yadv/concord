"""
Concord — Fine-tuning Dataset Preparation

WHAT THIS DOES:
1. Runs all 120 cases through the Concord pipeline
2. Converts each result into instruction-tuning format
3. Saves two files:
   - pipeline_results.jsonl  (raw pipeline output, used for eval in week 5)
   - finetune_dataset.jsonl  (instruction format, uploaded to Kaggle)

THE INSTRUCTION FORMAT:
Each training example looks like this:
{
  "instruction": "You are a KYC fraud risk scorer...",
  "input": "Contradictions found: dob mismatch... Photo risk: high...",
  "output": "VERDICT: contradicted\nRISK: high\nREASON: ..."
}

This is standard instruction-tuning format — the model learns to map
a structured input description to a structured verdict output.
"""

import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")


INSTRUCTION = (
    "You are a KYC fraud risk scorer. Given a summary of contradictions "
    "found across an applicant's application form, ID document, and photo "
    "verification, output a structured risk verdict.\n\n"
    "Output format (strictly follow this):\n"
    "VERDICT: clean | contradicted\n"
    "RISK: low | medium | high\n"
    "REASON: one sentence explaining the primary risk signal"
)


def build_input(result: dict) -> str:
    """Converts pipeline result into a structured input string."""
    contradictions = result.get("contradictions") or []
    image = result.get("image_assessment") or {}
    policies = result.get("retrieved_policies") or []

    parts = []

    if contradictions:
        for c in contradictions:
            parts.append(
                f"- {c['field']} mismatch: application says "
                f"'{c['application_says']}', ID says '{c['id_says']}'"
            )
    else:
        parts.append("- No field-level contradictions detected")

    photo_risk = image.get("overall_photo_risk", "low")
    photo_reason = image.get("risk_reason", "No significant risk detected")
    parts.append(f"- Photo risk level: {photo_risk} — {photo_reason}")

    if policies:
        rule_ids = [p["rule_id"] for p in policies]
        parts.append(f"- Applicable policy rules: {', '.join(rule_ids)}")

    return "Contradictions and signals:\n" + "\n".join(parts)


def build_output(result: dict, ground_truth: dict) -> str:
    """
    Builds the expected output string.
    Uses ground truth label but pipeline's explanation.
    This way the model learns from correct labels, not pipeline mistakes.
    """
    label = ground_truth["label"]
    ctype = ground_truth["contradiction_type"]

    risk = "low"
    if label == "contradicted":
        risk = "high" if ctype in ["age_mismatch", "address_mismatch", "photo_age_mismatch"] else "medium"

    if label == "clean":
        reason = "No contradictions detected across application, ID document, and photo."
    else:
        field_map = {
            "age_mismatch": "Date of birth differs between application and ID document.",
            "address_mismatch": "Residential address differs between application and ID document.",
            "name_mismatch": "Applicant name differs between application and ID document.",
            "income_occupation_mismatch": "Declared income is inconsistent with stated occupation.",
            "photo_age_mismatch": "Photo apparent age does not match the age implied by ID document.",
        }
        reason = field_map.get(ctype, "Contradiction detected in submitted documents.")

    return f"VERDICT: {label}\nRISK: {risk}\nREASON: {reason}"


def run_all_cases(cases: list, pipeline) -> list:
    """
    Runs every case through the pipeline.
    Adds a 0.5s delay between calls to respect Groq rate limits.
    """
    results = []
    total = len(cases)

    for i, case in enumerate(cases):
        print(f"  Running case {i+1}/{total}: {case['case_id']}...", end=" ")

        try:
            initial_state = {
                "case_id": case["case_id"],
                "application_text": case["application_text"],
                "id_document_text": case["id_document_text"],
                "photo_descriptor": case["photo_descriptor"],
            }
            result = pipeline.invoke(initial_state)
            result["_ground_truth"] = {
                "label": case["label"],
                "contradiction_type": case["contradiction_type"],
            }
            results.append(result)
            print("✓")

        except Exception as e:
            print(f"✗ ERROR: {e}")
            results.append({
                "case_id": case["case_id"],
                "_error": str(e),
                "_ground_truth": {
                    "label": case["label"],
                    "contradiction_type": case["contradiction_type"],
                },
            })

        # Rate limit protection — Groq free tier allows ~30 req/min
        time.sleep(0.5)

    return results


def prepare_finetune_dataset(results: list) -> list:
    """Converts pipeline results to instruction-tuning format."""
    dataset = []
    for result in results:
        if "_error" in result:
            continue

        ground_truth = result.get("_ground_truth", {})
        example = {
            "instruction": INSTRUCTION,
            "input": build_input(result),
            "output": build_output(result, ground_truth),
            "case_id": result.get("case_id"),
            "ground_truth_label": ground_truth.get("label"),
            "ground_truth_type": ground_truth.get("contradiction_type"),
        }
        dataset.append(example)

    return dataset


if __name__ == "__main__":
    from pipeline.graph import build_pipeline

    # Load cases
    cases_path = Path(__file__).parent.parent / "data" / "cases.jsonl"
    with open(cases_path) as f:
        cases = [json.loads(line) for line in f]

    print(f"Loaded {len(cases)} cases")
    print("Building pipeline...")
    pipeline = build_pipeline()

    # Run all cases
    print(f"\nRunning all {len(cases)} cases through pipeline...")
    print("(This will take ~2-3 minutes due to API rate limiting)\n")
    results = run_all_cases(cases, pipeline)

    # Save raw pipeline results (used in week 5 eval)
    results_path = Path(__file__).parent / "pipeline_results.jsonl"
    with open(results_path, "w") as f:
        for r in results:
            # Convert to serializable format
            serializable = {k: v for k, v in r.items()
                          if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
            f.write(json.dumps(serializable) + "\n")
    print(f"\nSaved {len(results)} pipeline results → {results_path}")

    # Convert to fine-tuning format
    dataset = prepare_finetune_dataset(results)

    # Split: 80% train, 20% test
    split = int(len(dataset) * 0.8)
    train_data = dataset[:split]
    test_data = dataset[split:]

    # Save
    finetune_path = Path(__file__).parent / "finetune_dataset.jsonl"
    train_path = Path(__file__).parent / "train.jsonl"
    test_path = Path(__file__).parent / "test.jsonl"

    with open(finetune_path, "w") as f:
        for ex in dataset:
            f.write(json.dumps(ex) + "\n")

    with open(train_path, "w") as f:
        for ex in train_data:
            f.write(json.dumps(ex) + "\n")

    with open(test_path, "w") as f:
        for ex in test_data:
            f.write(json.dumps(ex) + "\n")

    print(f"Fine-tuning dataset: {len(dataset)} examples")
    print(f"  Train: {len(train_data)} → {train_path}")
    print(f"  Test : {len(test_data)} → {test_path}")

    # Show one example
    print("\nSample training example:")
    print(json.dumps(dataset[0], indent=2))