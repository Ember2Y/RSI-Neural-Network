"""Regenerate the expanded Chinese course report from frozen V4 analysis JSON."""
from filelock import FileLock
from common import read_json
from experiments.v4_common import BASE, verify_historical
from experiments.v4_documents import write_full, write_budget, write_ablation, update_course
from experiments.v4_search import METHODS, SLUGS
from experiments.v4_results_report import LAST

with FileLock(BASE/".v4_execution.lock",timeout=0):
    verify_historical()
    analysis=read_json(BASE/"analysis.json")
    if analysis["status"]!="completed":
        raise RuntimeError("Completed analysis is required")
    conv=read_json(BASE/"convergence/analysis.json")["strategies"]
    rows=analysis["search_runs"]
    reviews=analysis["candidate_reviews"]
    outcomes={}
    for row in analysis["final_groups"]:
        outcomes[row["method"],row["search_epochs"],row["final_epochs"]]=row
    contrasts=analysis["primary_auxiliary_contrasts"]
    resources=analysis["resources"]
    cohorts=analysis["search_groups"]
    transfer=analysis["validation_transfer"]
    arms=(*METHODS,LAST)
    write_budget(outcomes,contrasts)
    write_ablation(rows,outcomes,contrasts,arms,cohorts)
    write_full(conv,rows,reviews,outcomes,contrasts,resources,arms,cohorts,transfer)
    # Submission restructuring is performed by submission_report, preserving old archives.
print("Expanded report and linked chapters regenerated from immutable analysis.json")
