"""Read-only analysis entry points for the frozen V4 execution driver."""

def convergence(out):
    from experiments.v4_convergence_report import build
    return build(out)

def results(conv, all_runs, reviewed, final):
    from experiments.v4_results_report import build
    return build(conv, all_runs, reviewed, final)


def rebuild():
    """Rebuild reports without training, network requests or opening dataset files."""
    from filelock import FileLock
    from common import read_json
    from experiments.v4_common import BASE, PROTOCOL, verify_historical
    from experiments.v4_search import METHODS, SLUGS
    with FileLock(BASE/".v4_execution.lock",timeout=0):
        verify_historical()
        conv=read_json(BASE/"convergence/summary.json")
        review=read_json(BASE/"review/summary.json")
        final=read_json(BASE/"final/summary.json")
        if any(x["status"]!="completed" for x in (conv,review,final)):
            raise RuntimeError("Complete convergence, review and final summaries are required")
        runs={}
        for ep,methods in ((20,METHODS[:1]),(40,METHODS)):
            for method in methods:
                prefix="budget_factorial/search_20" if ep==20 else ("full_gepa" if method==METHODS[0] else f"ablation/{SLUGS[method]}")
                for seed in PROTOCOL["training"]["seeds"]["search"]:
                    runs[ep,method,seed]=read_json(BASE/prefix/f"seed_{seed}"/"summary.json")
        return results(conv,runs,review,final)


if __name__=="__main__":
    rebuild()
