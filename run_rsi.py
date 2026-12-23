"""Official GEPA optimize_anything integration with real evaluation budgets."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
from api_client import GatewayClient, GatewayError
from common import ROOT, Strategy, initial_strategy, new_run, read_json, validate_budget, write_json, utc_now, source_fingerprints
from data import load_search_data
from evaluator import Evaluator

OBJECTIVE = "Maximize the measured Fashion-MNIST validation accuracy by improving a six-field neural-network training strategy JSON."
BACKGROUND = """Only optimize a JSON object with exactly these keys.
learning_rate is in [0.0001, 0.01].
hidden_dim is one of 128, 256, 512.
dropout is in [0.0, 0.5].
weight_decay is in [0.0, 0.001].
batch_size is one of 64, 128, 256.
optimizer is Adam or SGD.
Training always starts from scratch for exactly 2 epochs with a fixed seed and fixed train/validation split.
Weights are optimized by backpropagation. You cannot change the evaluator, epoch budget, data, seeds or model code.
Propose a changed configuration after considering measured feedback. Never invent scores.
The candidate artifact must be valid JSON only. No Python, shell commands or extra keys."""

def unwrap(candidate):
    if isinstance(candidate, str):
        return candidate
    if isinstance(candidate, dict) and len(candidate) == 1:
        return next(iter(candidate.values()))
    return candidate

class AuditCallback:
    def __init__(self, evaluator, run_dir):
        self.evaluator, self.run_dir = evaluator, Path(run_dir)
        self.parent = None
        self.reflection = None
        self.events = []

    def find_record(self, candidate):
        try:
            strategy = Strategy.parse(unwrap(candidate))
        except (ValueError, TypeError):
            return None
        return next((r for r in reversed(self.evaluator.records) if r["candidate"] == strategy.to_dict()), None)

    def on_candidate_selected(self, event):
        self.parent = self.find_record(event["candidate"])

    def on_proposal_start(self, event):
        self.parent = self.find_record(event["parent_candidate"])
        self.reflection = {"source": "official_gepa", "iteration": event["iteration"],
                           "reflective_dataset": event["reflective_dataset"]}

    def on_proposal_end(self, event):
        self.reflection = {**(self.reflection or {}), "raw_lm_outputs": event.get("raw_lm_outputs", {}),
                           "new_instructions": event["new_instructions"]}
        self.events.append({"timestamp_utc": utc_now(), "parent_version": self.parent["new_version"] if self.parent else None,
                            **self.reflection})
        write_json(self.run_dir / "reflection_events.json", self.events)

def run_search(budget=12, train_size=6000, validation_size=2000, seed=42, detailed=True, prefix=None):
    validate_budget(budget)
    from gepa.optimize_anything import optimize_anything, GEPAConfig, EngineConfig, ReflectionConfig
    run_dir = new_run(prefix or ("gepa_rsi" if detailed else "no_diagnostic"))
    client = GatewayClient()
    evaluator = None
    try:
        source_hashes = source_fingerprints()
        preflight = client.test_connection()
        write_json(run_dir / "api_preflight.json", preflight)
        if not preflight["chat_ok"]:
            raise GatewayError("API preflight failed. " + " ".join(preflight["errors"]))
        preflight_counts = dict(client.counts)
        bundle = load_search_data(train_size, validation_size)
        evaluator = Evaluator(bundle, run_dir, epochs=2, seed=seed, budget=budget, detailed=detailed)
        callback = AuditCallback(evaluator, run_dir)
        memo = {}
        cache_hits = [0]
        def evaluate_candidate(candidate):
            # Canonical memoization also treats JSON whitespace/key order as the same strategy.
            try:
                cache_key = Strategy.parse(candidate).fingerprint()
            except (ValueError, TypeError):
                cache_key = str(candidate)
            if cache_key in memo:
                cache_hits[0] += 1
                return memo[cache_key]
            result = evaluator.evaluate(candidate, parent=callback.parent, reflection_feedback=callback.reflection)
            memo[cache_key] = result
            return result

        def reflection_model(prompt):
            messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
            prior = [{"candidate": r["candidate"], "validation_accuracy": r["validation_accuracy"],
                      "validation_loss": r["validation_loss"]} for r in evaluator.records if r["trained"]]
            messages.append({"role": "user", "content": "Previously measured strategies are listed below. Propose a distinct configuration. Use these measurements as evidence, and do not invent new measurements.\n" + json.dumps(prior)})
            return client.call_model(messages)

        config = GEPAConfig(
            engine=EngineConfig(max_metric_calls=None, max_candidate_proposals=budget * 4,
                                parallel=False, max_workers=1, cache_evaluation=True,
                                candidate_selection_strategy="current_best", seed=seed,
                                run_dir=str(run_dir / "gepa_state"), use_cloudpickle=False,
                                display_progress_bar=False, raise_on_exception=True),
            reflection=ReflectionConfig(reflection_lm=reflection_model, reflection_minibatch_size=1),
            callbacks=[callback],
            stop_callbacks=lambda state: evaluator.training_evaluations >= budget,
        )
        result = optimize_anything(seed_candidate=initial_strategy().to_json(), evaluator=evaluate_candidate,
                                   objective=OBJECTIVE, background=BACKGROUND, config=config)
        if source_hashes != source_fingerprints():
            raise RuntimeError("Protected evaluation sources changed during search")
        trained = [r for r in evaluator.records if r["trained"]]
        closed_loop = len(trained) >= 2 and bool(callback.events) and any(r["parameter_changes"] for r in trained[1:])
        summary = {"kind": "gepa_rsi" if detailed else "no_diagnostic", "status": "completed",
                   "run_dir": str(run_dir), "protected_source_sha256": source_hashes, "gepa_version": importlib.metadata.version("gepa"),
                   "model": client.model, "base_url": client.base_url, "requested_budget": budget, "budget_enforcement": "real-training counter and official stop_callbacks",
                   "real_training_evaluations": evaluator.training_evaluations, "successful_training_evaluations": len(trained),
                   "candidate_attempts": evaluator.attempts, "canonical_cache_hits": cache_hits[0],
                   "gepa_total_metric_calls": result.total_metric_calls,
                   "gepa_accepted_candidate_count": len(result.candidates), "gepa_parents": result.parents,
                   "gepa_validation_scores": result.val_aggregate_scores, "gepa_best_idx": result.best_idx,
                   "gepa_best_candidate": result.best_candidate,
                   "reflection_proposals": len(callback.events), "closed_loop_verified": closed_loop,
                   "preflight_request_counts": preflight_counts,
                   "search_request_counts": {k:client.counts[k]-preflight_counts[k] for k in client.counts},
                   "epochs": 2, "seed": seed, "train_size": train_size, "validation_size": validation_size,
                   "split_id": bundle.split_id, "best_record": evaluator.best_record,
                   "baseline_record": trained[0] if trained else None,
                   "accuracy_improvement": evaluator.best_record["validation_accuracy"]-trained[0]["validation_accuracy"] if trained else None}
        if not closed_loop:
            summary["status"] = "incomplete"
            summary["note"] = "A changed candidate was not successfully generated and trained. This run is not a verified RSI loop."
        if evaluator.training_evaluations < budget:
            summary["budget_note"] = "The proposal cap or GEPA stopping condition ended search before the requested real-training budget."
        write_json(run_dir / "summary.json", summary)
        write_json(ROOT / "results" / "metrics" / (summary["kind"] + "_latest.json"), summary)
        if not closed_loop:
            raise RuntimeError("RSI closed-loop verification failed. See this run's summary.json.")
        return summary
    except Exception as exc:
        write_json(run_dir / "failure.json", {"status": "failed", "error_type": type(exc).__name__,
                   "message": str(exc).replace(client.api_key, "[REDACTED]"), "run_dir": str(run_dir),
                   "real_training_evaluations": evaluator.training_evaluations if evaluator else 0,
                   "request_counts": client.counts})
        raise
    finally:
        client.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real official GEPA search. Requires passing API preflight.")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--validation-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-diagnostic", action="store_true")
    args = parser.parse_args()
    try:
        summary = run_search(args.budget,args.train_size,args.validation_size,args.seed,not args.no_diagnostic)
        print(json.dumps({k:v for k,v in summary.items() if k not in ("best_record","baseline_record")},ensure_ascii=True,indent=2))
    except (GatewayError, RuntimeError, ValueError) as exc:
        print("RSI stopped:", str(exc))
        raise SystemExit(2)
