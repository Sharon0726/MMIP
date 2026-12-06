"""Run generated image code in a Linux namespace with read-only input and no network."""
import ast, os, subprocess, sys, resource, time
from pathlib import Path
from common import ROOT, dump
def run_generated(code,run_id):
 tree=ast.parse(code)
 for node in ast.walk(tree):
  if isinstance(node,(ast.Import,ast.ImportFrom)):
   names=[a.name.split(".")[0] for a in node.names] if isinstance(node,ast.Import) else [(node.module or "").split(".")[0]]
   if any(n not in {"cv2","numpy","json"} for n in names):raise ValueError("Only cv2, numpy and json imports permitted")
  if isinstance(node,ast.Attribute) and node.attr.startswith("_"):raise ValueError("Private attribute access rejected")
  if isinstance(node,ast.Name) and node.id in {"exec","eval","compile","open","__import__","getattr","setattr","globals","locals"}:raise ValueError("Unsafe builtin rejected")
 target=ROOT/"generated"/run_id;target.mkdir(parents=True,exist_ok=True)
 script=target/"program.py";script.write_text(code,encoding="utf-8")
 command=["bwrap","--unshare-all","--die-with-parent","--new-session"]
 for path in ["/usr","/lib","/lib64","/bin",str(Path(sys.base_prefix).parents[1]),str(ROOT.parent/".venv")]:
  if Path(path).exists():command+=["--ro-bind",path,path]
 command+=["--proc","/proc","--dev","/dev","--tmpfs","/tmp","--ro-bind",str(ROOT/"data"),"/input","--bind",str(target),"/output","--chdir","/output",sys.executable,"/output/program.py"]
 def limits():
  resource.setrlimit(resource.RLIMIT_CPU,(20,20))
  resource.setrlimit(resource.RLIMIT_AS,(3*1024**3,3*1024**3))
  resource.setrlimit(resource.RLIMIT_FSIZE,(30*1024**2,30*1024**2))
 result=subprocess.run(command,env={"PATH":"/usr/bin:/bin","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""},capture_output=True,text=True,timeout=30,preexec_fn=limits)
 out={"returncode":result.returncode,"stdout":result.stdout[-8000:],"stderr":result.stderr[-3000:],"program":str(script.relative_to(ROOT)),"files":[str(p.relative_to(ROOT)) for p in target.iterdir() if p.suffix==".png"],"sandbox":"bubblewrap; network disabled; input read-only; isolated output; CPU/memory/time limits"}
 dump(target/"execution.json",out)
 return out
