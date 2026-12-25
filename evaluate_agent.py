import argparse
import json
import os
import re
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import agent

RESULTS_FILE = Path("results/results.json")
RERUN_FILE = Path("results/results_rerun.json")  # --force writes here, so earlier runs stay unchanged
CALLS_PER_CASE = 5  # a usual case: ticket, order, one or two searches, decision
STOP = threading.Event()  # a flag all workers can see


# Run one case on its own temporary copy of the server and database.
def run_case(case):
    if STOP.is_set():
        return None  # an earlier case hit a limit, so do not start this one
    folder = Path(tempfile.mkdtemp())
    shutil.copy("mcp_server.py", folder)
    shutil.copy("returns.db", folder)
    shutil.copytree("rag", folder / "rag")
    shutil.copytree("chroma_db", folder / "chroma_db")
    try:  # the model gets only the first two values
        return agent.handle_ticket(case["order_id"], case["customer_message"],
                                   str(folder / "mcp_server.py"), f"case {case['case_id']}, ")
    except ConnectionError:  # rate limit, quota, timeout or no connection
        STOP.set()
        raise


# Read the options written after the file name in the terminal.
def read_options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", help="only these case ids, for example 1,2,3")
    parser.add_argument("--workers", type=int, default=1, help="how many cases run at once")
    parser.add_argument("--force", action="store_true",
                        help="run the cases again, saving to results/results_rerun.json or to --out")
    parser.add_argument("--out", type=Path, default=RESULTS_FILE, help="the file to save results in")
    parser.add_argument("--dry-run", action="store_true", help="only estimate the model calls")
    return parser.parse_args()


# Describe the refund for the report. The server writes the amount in the reason of an approval.
def refunded(result):
    if result["decision"] != "approve":
        return "0 SAR"  # rejected, escalated or still waiting for a human
    amount = re.search(r'"refunded_sar":\s*([\d.]+)', result["reason"])
    return f"{amount.group(1)} SAR" if amount else "amount unknown"


# Print each decision with its refund, then the scores, every wrong decision and every policy_ref miss.
def print_report(cases, results):
    done = [case for case in cases if str(case["case_id"]) in results]
    correct, wrong, missed = 0, [], []
    for case in done:
        result = results[str(case["case_id"])]
        print(f"case {case['case_id']}: {result['decision']}, refunded {refunded(result)}")
        if result["policy_ref"] not in case["expected_policy_ref"]:
            missed.append(f"case {case['case_id']}: expected {' or '.join(case['expected_policy_ref'])}, "
                          f"got {result['policy_ref']}")
        if result["decision"] == case["expected_decision"]:
            correct += 1
        else:
            wrong.append(f"case {case['case_id']}: expected {case['expected_decision']}, "
                         f"got {result['decision']} ({result['policy_ref']}): {result['reason']}")
    print(f"\nFinished cases: {len(done)} of {len(cases)}")
    if done:
        print(f"Decision accuracy: {correct}/{len(done)} = {correct / len(done):.1%}")
        cited = len(done) - len(missed)
        print(f"Policy_ref hit rate: {cited}/{len(done)} = {cited / len(done):.1%}")
        print("Wrong decisions:", *(wrong or ["none"]), sep="\n  ")
        print("Policy_ref misses:", *(missed or ["none"]), sep="\n  ")


# Run the cases that are not saved yet, saving each one as soon as it finishes.
def evaluate():
    options = read_options()
    os.environ["REFERENCE_DATE"] = "2026-12-21"  # the date the cases were written for
    cases = json.loads(Path("eval_cases.json").read_text(encoding="utf-8"))["cases"]
    if options.cases:
        cases = [case for case in cases if str(case["case_id"]) in options.cases.split(",")]
    # --force without another file name must not change the first results.
    file = RERUN_FILE if options.force and options.out == RESULTS_FILE else options.out
    results = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    if options.force:
        for case in cases:
            results.pop(str(case["case_id"]), None)  # forget the last rerun of this case
    todo = [case for case in cases if str(case["case_id"]) not in results]
    print(f"{len(todo)} cases to run: about {len(todo) * CALLS_PER_CASE} model calls, "
          f"at most {len(todo) * agent.MAX_STEPS}")
    if options.dry_run:
        return

    with ThreadPoolExecutor(options.workers) as pool:
        running = {pool.submit(run_case, case): str(case["case_id"]) for case in todo}
        for finished in as_completed(running):
            case_id = running[finished]
            try:
                result = finished.result()
            except Exception as error:  # not saved, so the next run tries it again
                print(f"Case {case_id} FAILED: {error}")
                continue
            if result is None:
                continue  # skipped after a stop
            results[case_id] = result
            file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Case {case_id} saved: {results[case_id]}")
    if STOP.is_set():
        print("\nSTOPPED early. Finished cases are saved; run the same command again later.")
    print_report(cases, results)


# Run only when started with: python evaluate_agent.py
if __name__ == "__main__":
    evaluate()
