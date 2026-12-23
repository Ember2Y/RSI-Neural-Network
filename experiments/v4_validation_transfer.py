"""Descriptive comparison between validation gains and paired final test results."""
import statistics as st

from experiments.v4_convergence_report import mean_sd


def summarize(runs,outcomes):
    data=[]
    for r in runs:
        if r["method"]!="Full GEPA":
            continue
        for final_ep in (20,40):
            j=next(x for x in outcomes["Full GEPA",r["epochs"],final_ep]["search_blocks"]
                   if x["search_seed"]==r["search_seed"])
            data.append({"search_epochs":r["epochs"],"final_epochs":final_ep,"search_seed":r["search_seed"],
                         "validation_gain_vs_search_start_pp":r["validation_gain_pp"],
                         "validation_gain":r["validation_gain_pp"]>0,
                         "test_diff_vs_original_baseline_pp":j["matched_baseline"]["mean_pp"],
                         "test_beats_original_baseline":j["matched_baseline"]["mean_pp"]>0,
                         "test_loss":j["mean_test_loss"],"test_accuracy_pct":j["mean_test_accuracy_pct"]})
    by_cell=[]
    for a in (20,40):
        for b in (20,40):
            z=[item for item in data if (item["search_epochs"],item["final_epochs"])==(a,b)]
            v=[r["validation_gain_vs_search_start_pp"] for r in z]
            t=[r["test_diff_vs_original_baseline_pp"] for r in z]
            by_cell.append({"search_epochs":a,"final_epochs":b,"search_blocks":len(z),
              "validation_gain_pp":mean_sd(v),"paired_test_delta_pp":mean_sd(t),
              "validation_gain_and_test_delta_non_positive":sum(x>0 and y<=0 for x,y in zip(v,t,strict=True)),
              "observations_with_positive_validation_gain":sum(x>0 for x in v)})
    return {"by_search_block":data,"by_cell":by_cell,
            "limitation":"Search start differs from the fixed test baseline in dropout. Validation gain and final-baseline test delta are distinct metrics. This is not an unbiased selection-bias estimate."}
