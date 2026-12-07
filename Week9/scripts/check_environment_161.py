"""CPU-only portability and safety checks for the migrated 161 environment."""
import os,sys,json,subprocess,time,copy
from pathlib import Path
from types import SimpleNamespace
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from common import dump
from sandbox import run_generated
import gpu_guard as guard
import torch,cv2,numpy,transformers
checks={}
rid="environment_161_"+str(int(time.time()))
code='import cv2,json\nim=cv2.imread("/input/color_scene.png")\ncv2.imwrite("/output/input_copy.png",im)\nprint(json.dumps({"width":int(im.shape[1]),"height":int(im.shape[0])}))'
result=run_generated(code,rid)
checks["sandbox_read_write"]=result["returncode"]==0 and json.loads(result["stdout"])=={"width":320,"height":240}
checks["sandbox_restricts_imports"]=False
try:run_generated("import socket",rid+"_rejected")
except ValueError:checks["sandbox_restricts_imports"]=True
checks["sandbox_restricts_output_path"]=False
try:run_generated("print(1)","../outside")
except ValueError:checks["sandbox_restricts_output_path"]=True
expected={"uid":128,"owner":"gdm","argv0":"/usr/lib/xorg/Xorg","start_ticks":"100","max_memory_mib":80}
observed={k:expected[k] for k in ["uid","owner","argv0","start_ticks"]}
process=SimpleNamespace(usedGpuMemory=56*1024**2)
checks["audited_gdm_baseline_accepted"]=guard.matches_pinned_display(process,expected,observed)
for key,value in [("uid",1000),("owner","user"),("argv0","/usr/bin/python3"),("start_ticks","101")]:
 changed=copy.deepcopy(observed);changed[key]=value
 checks["display_rejects_changed_"+key]=not guard.matches_pinned_display(process,expected,changed)
checks["display_rejects_excess_memory"]=not guard.matches_pinned_display(SimpleNamespace(usedGpuMemory=81*1024**2),expected,observed)
regression=subprocess.run([sys.executable,str(ROOT/"scripts/test_gpu_guard.py")],capture_output=True,text=True)
checks["original_guard_regressions_pass"]=regression.returncode==0
os.environ["MMIP_DISPLAY_POLICY"]=str(ROOT/"results/gdm_baseline_161.json")
os.environ["MMIP_GUARD_LOG"]="gpu_guard_161.jsonl"
telemetry=guard.query()
checks["display_baseline_rejects_other_gpu"]=not guard.display_baseline(SimpleNamespace(pid=1232,usedGpuMemory=56*1024**2),"GPU-not-the-audited-device")
checks["gpu_telemetry_readable"]=len(telemetry)>0
versions={"python":sys.version,"torch":torch.__version__,"torch_cuda":torch.version.cuda,"transformers":transformers.__version__,"opencv":cv2.__version__,"numpy":numpy.__version__}
dump(ROOT/"results/environment_161_checks.json",{"checks":checks,"passed":all(checks.values()),"sandbox_execution":result,"guard_regression_output":regression.stdout+regression.stderr,"telemetry_snapshot":telemetry,"versions":versions})
print(json.dumps({"checks":checks,"telemetry":telemetry,"versions":versions},indent=2))
sys.exit(0 if all(checks.values()) else 2)
