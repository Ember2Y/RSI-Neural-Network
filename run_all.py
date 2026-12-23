"""Execute the required workflow serially and stop on any failed gate."""
from pathlib import Path
import json
import os
import subprocess
import sys
from common import ROOT, new_run, write_json, utc_now

def main():
    run_dir=new_run("workflow")
    steps=[
      ("environment",["doctor.py"]),
      ("api",["api_client.py"]),
      ("tests",["-m","pytest","-q","--junitxml=results/metrics/pytest.xml"]),
      ("baseline",["-m","experiments.baseline"]),
      ("minimal_rsi",["run_rsi.py","--budget","2"]),
      ("full_rsi",["run_rsi.py","--budget","12"]),
      ("ablations",["-m","experiments.ablation","--mode","all","--budget","12"]),
      ("final_test",["-m","experiments.final_test","--epochs","2"]),
      ("verify_delivery",["verify_delivery.py"]),
      ("figures",["plot_results.py"]),
      ("report",["-m","report.build_summary"]),
    ]
    history=[]
    env=os.environ.copy()
    env["RSI_RUN_LIVE_API_TESTS"]="1"
    env["PYTHONUTF8"]="1"
    for name,args in steps:
        print("START",name,utc_now(),flush=True)
        log=run_dir/(name+".log")
        with log.open("w",encoding="utf-8") as out:
            process=subprocess.run([sys.executable,"-X","utf8","-u",*args],cwd=ROOT,env=env,
                                   stdout=out,stderr=subprocess.STDOUT)
        row={"name":name,"returncode":process.returncode,"log":str(log),"finished_utc":utc_now()}
        history.append(row)
        write_json(run_dir/"workflow_status.json",{"steps":history,"status":"failed" if process.returncode else "running"})
        print("END",name,"returncode",process.returncode,"log",log,flush=True)
        if process.returncode:
            print(log.read_text(encoding="utf-8")[-10000:],flush=True)
            raise SystemExit(process.returncode)
        if name=="minimal_rsi":
            summary=json.loads((ROOT/"results/metrics/gepa_rsi_latest.json").read_text(encoding="utf-8"))
            if not summary["closed_loop_verified"] or summary["real_training_evaluations"]!=2:
                raise RuntimeError("Minimum RSI loop gate did not pass")
            write_json(ROOT/"results/metrics/minimal_rsi_verified.json",summary)
    write_json(run_dir/"workflow_status.json",{"steps":history,"status":"completed"})
    print("WORKFLOW_COMPLETE",run_dir,flush=True)

if __name__=="__main__":
    main()
