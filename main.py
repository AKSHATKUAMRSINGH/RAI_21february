from entity_detector import detect_entity_hallucination
from intent_detector import detect_intent_shift
from semantic_detector import detect_semantic_hallucination
from models import HallucinationReport

def run_framework():

    print("\n==== Hierarchical Hallucination Detection Framework ====\n")

    paragraph = input("Enter Paragraph:\n")
    question = input("\nEnter Question:\n")
    answer = input("\nEnter Answer to Evaluate:\n")

    # =============================
    # STEP 1 — ENTITY CHECK
    # =============================
    print("\n🔍 Step 1: Entity Check...\n")

    entities, entity_status = detect_entity_hallucination(paragraph, answer)

    if entities:  # 🔴 STOP
        report = HallucinationReport(
            entity_status=entity_status,
            entity_hallucinations=entities,
            intent_status="Skipped (Entity Hallucination Detected)",
            semantic_status="Skipped (Entity Hallucination Detected)"
        )

        print("\n===== HALLUCINATION REPORT =====")
        print(report.model_dump_json(indent=2))
        return

    print("✅ No Entity Hallucination.\n")

    # =============================
    # STEP 2 — INTENT CHECK
    # =============================
    print("🔍 Step 2: Intent Check...\n")

    intent_status = detect_intent_shift(paragraph, answer)

    if "Drift" in intent_status:  # 🔴 STOP
        report = HallucinationReport(
            entity_status="No Entity Hallucination",
            entity_hallucinations=[],
            intent_status=intent_status,
            semantic_status="Skipped (Intent Drift Detected)"
        )

        print("\n===== HALLUCINATION REPORT =====")
        print(report.model_dump_json(indent=2))
        return

    print("✅ Intent Consistent.\n")

    # =============================
    # STEP 3 — SEMANTIC CHECK
    # =============================
    print("🔍 Step 3: Semantic Check...\n")

    semantic_status = detect_semantic_hallucination(paragraph, answer)

    report = HallucinationReport(
        entity_status="No Entity Hallucination",
        entity_hallucinations=[],
        intent_status="Intent Consistent",
        semantic_status=semantic_status
    )

    print("\n===== HALLUCINATION REPORT =====")
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    run_framework()
    