import json
from pathlib import Path

from rag.search import search_policy

CASES_FILE = "eval_cases.json"


# Print how often an expected clause is in the top 3 and top 5, and the misses.
def evaluate():
    cases = json.loads(Path(CASES_FILE).read_text(encoding="utf-8"))["cases"]

    # Search with the customer message only; other fields would leak the answer.
    for case in cases:
        clauses = search_policy(case["customer_message"], top_k=5)
        case["retrieved"] = [clause["clause_ref"] for clause in clauses]

    for k in (3, 5):
        hits = 0
        print(f"\nMisses@{k}:")
        for case in cases:
            top = case["retrieved"][:k]
            # A hit means at least one expected clause is in the top k.
            if any(ref in top for ref in case["expected_policy_ref"]):
                hits += 1
            else:
                print(f"  case {case['case_id']}: expected {case['expected_policy_ref']}, got {top}")
        print(f"Hit rate@{k}: {hits}/{len(cases)} = {hits / len(cases):.1%}")


# Run only when started with: python -m rag.evaluate
if __name__ == "__main__":
    evaluate()
