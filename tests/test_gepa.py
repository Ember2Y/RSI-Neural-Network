"""Offline official GEPA contract test. No fabricated scientific experiment data."""
import json
from common import initial_strategy
from gepa.optimize_anything import optimize_anything, GEPAConfig, EngineConfig, ReflectionConfig

def test_official_callable_and_two_evaluation_budget(tmp_path):
    # This contract fixture tests routing and cache semantics. It is not an experiment.
    initial=initial_strategy().to_dict()
    changed={**initial,"hidden_dim":256}
    calls=[]
    lm_calls=[]
    def evaluator(candidate):
        parsed=json.loads(candidate)
        calls.append(parsed)
        return (0.2 if parsed["hidden_dim"]==128 else 0.3), {"fixture":"contract only"}
    def lm(prompt):
        lm_calls.append(prompt)
        return "```json\n"+json.dumps(changed)+"\n```"
    result=optimize_anything(seed_candidate=json.dumps(initial),evaluator=evaluator,
        objective="Change hidden_dim to 256 and return JSON only.",
        config=GEPAConfig(engine=EngineConfig(max_metric_calls=None,max_candidate_proposals=8,
            cache_evaluation=True,parallel=False,max_workers=1,run_dir=str(tmp_path),use_cloudpickle=False),
            reflection=ReflectionConfig(reflection_lm=lm),stop_callbacks=lambda state:len(calls)>=2))
    assert len(calls)==2 and lm_calls
    assert result.total_metric_calls>=len(calls)  # GEPA bookkeeping includes cached parent scoring.
    assert json.loads(result.best_candidate)["hidden_dim"]==256
