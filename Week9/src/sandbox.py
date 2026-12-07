"""Run generated image code in a Linux namespace with read-only input and no network."""
import ast, os, subprocess, sys, resource, time
from pathlib import Path
from common import ROOT, dump
def run_generated(code,run_id):
 target=(ROOT/"generated"/run_id).resolve()
 if not target.is_relative_to((ROOT/"generated").resolve()):raise ValueError("Generated output must stay under generated/")
 target.mkdir(parents=True,exist_ok=True)
 script=target/"program.py";script.write_text(code,encoding="utf-8")
 try:tree=ast.parse(code)
 except SyntaxError as e:
  dump(target/"execution.json",{"executed":False,"validation_error":str(e),"program":str(script.relative_to(ROOT))})
  raise
 for node in ast.walk(tree):
  if isinstance(node,(ast.Import,ast.ImportFrom)):
   names=[a.name.split(".")[0] for a in node.names] if isinstance(node,ast.Import) else [(node.module or "").split(".")[0]]
   if any(n not in {"cv2","numpy","json"} for n in names):raise ValueError("Only cv2, numpy and json imports permitted")
  if isinstance(node,ast.Attribute) and node.attr.startswith("_"):raise ValueError("Private attribute access rejected")
  if isinstance(node,ast.Name) and node.id in {"exec","eval","compile","open","__import__","getattr","setattr","globals","locals"}:raise ValueError("Unsafe builtin rejected")
 command=["bwrap","--unshare-all","--die-with-parent","--new-session"]
 mounts=[Path("/usr"),Path("/lib"),Path("/lib64"),Path("/bin")]
 for extra in [Path(sys.base_prefix).resolve(),Path(sys.prefix).resolve()]:
  if extra==Path("/"):raise ValueError("Refuse to expose the filesystem root")
  if not any(extra==p or extra.is_relative_to(p) for p in mounts):mounts.append(extra)
 for path in mounts:
  if path.exists():command+=["--ro-bind",str(path),str(path)]
 command+=["--proc","/proc","--dev","/dev","--tmpfs","/tmp","--ro-bind",str(ROOT/"data"),"/input","--bind",str(target),"/output","--chdir","/output",os.path.abspath(sys.executable),"/output/program.py"]
 def limits():
  resource.setrlimit(resource.RLIMIT_CPU,(20,20))
  resource.setrlimit(resource.RLIMIT_AS,(3*1024**3,3*1024**3))
  resource.setrlimit(resource.RLIMIT_FSIZE,(30*1024**2,30*1024**2))
 result=subprocess.run(command,env={"PATH":"/usr/bin:/bin","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""},capture_output=True,text=True,timeout=30,preexec_fn=limits)
 out={"returncode":result.returncode,"stdout":result.stdout[-8000:],"stderr":result.stderr[-3000:],"program":str(script.relative_to(ROOT)),"files":[str(p.relative_to(ROOT)) for p in target.iterdir() if p.suffix==".png"],"sandbox":"bubblewrap; network disabled; input read-only; isolated output; CPU/memory/time limits"}
 dump(target/"execution.json",out)
 return out
