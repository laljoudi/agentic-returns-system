"""Measure retrieval: python -m rag.evaluate

Hit rate@k: share of cases with at least one expected clause in the top k.
All refs@k: share of cases with every expected clause in the top k (stricter;
some cases need two clauses).
"""

import json

from rag.config import CHROMA_DIR, EVAL_CASES_PATH
from rag.search import search_policy

KS = (3, 5)


def load_cases(path=EVAL_CASES_PATH):
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def evaluate(cases, embedder, chroma_dir=CHROMA_DIR):
    rows = []
    for case in cases:
        # Only the customer message is used; other fields would leak the answer.
        found = search_policy(case["customer_message"], max(KS),
                              embedder=embedder, chroma_dir=chroma_dir)
        rows.append({
            "case_id": case["case_id"],
            "query": case["customer_message"],
            "expected": case["expected_policy_ref"],
            "retrieved": [clause["clause_ref"] for clause in found],
        })

    def rate(test, k):
        hits = [test(ref in row["retrieved"][:k] for ref in row["expected"]) for row in rows]
        return sum(hits) / len(hits)

    return {
        "rows": rows,
        "hit_rate": {k: rate(any, k) for k in KS},
        "all_refs": {k: rate(all, k) for k in KS},
    }


def misses(report, k):
    return [row for row in report["rows"]
            if not set(row["expected"]) & set(row["retrieved"][:k])]


def print_report(report, model_name):
    print(f"Model: {model_name}   Cases: {len(report['rows'])}")
    for k in KS:
        print(f"hit rate@{k}: {report['hit_rate'][k]:.1%}   "
              f"all refs@{k}: {report['all_refs'][k]:.1%}")
    for k in KS:
        missed = misses(report, k)
        print(f"\nMisses@{k}: {len(missed)}")
        for row in missed:
            print(f"  case {row['case_id']}: {row['query']}")
            print(f"    expected:  {', '.join(row['expected'])}")
            print(f"    retrieved: {', '.join(row['retrieved'][:k])}")


def main():
    from rag.embeddings import GeminiEmbedder

    embedder = GeminiEmbedder()
    print_report(evaluate(load_cases(), embedder),
                 f"{embedder.model.name} ({embedder.model.dimension})")


if __name__ == "__main__":
    main()
