"""Run one guarded supplement, release its GPU, then validate/render on CPU."""
import os,sys,subprocess,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
state_path=ROOT.parent/"progress.json"
def state(**values):
 s=json.loads(state_path.read_text());s.update(values);state_path.write_text(json.dumps(s,ensure_ascii=False,indent=2))
env=os.environ.copy();env.update(MMIP_HOST="161",MMIP_DEVICE="cuda",MMIP_DISPLAY_POLICY=str(ROOT/"results/gdm_baseline_161.json"),MMIP_GUARD_LOG="gpu_guard_161.jsonl",OMP_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
command=[sys.executable,str(ROOT/"scripts/gpu_guard.py"),sys.executable,str(ROOT/"scripts/run_skill_repair_161.py")]
p=subprocess.Popen(command,cwd=ROOT,env=env)
state(status="161 guarded supplemental Skill repair running or waiting for an idle GPU",guard_pid=p.pid,active_log="work/finalize_161.log",pause_requested=False,automation_status="disabled by user")
rc=p.wait()
state(guard_pid=None,skill_repair_exit=rc,status="161 model phase finished; validating evidence on CPU")
if rc!=0:
 state(status="161 supplemental model phase needs review")
 sys.exit(rc)
env.update(CUDA_VISIBLE_DEVICES="",MMIP_DEVICE="cpu")
verify=subprocess.run([sys.executable,str(ROOT/"scripts/verify_results.py")],cwd=ROOT,env=env)
build=subprocess.run([sys.executable,str(ROOT/"scripts/build_report.py")],cwd=ROOT,env=env)
state(verification_exit=verify.returncode,report_exit=build.returncode,status="All evidence verified; visual review and final GitHub upload pending" if verify.returncode==0 and build.returncode==0 else "161 final evidence/report needs review")
print("FINALIZE_161_COMPLETE",verify.returncode,build.returncode,flush=True)
sys.exit(verify.returncode or build.returncode)
