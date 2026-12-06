"""Acquire one genuinely idle GPU; never kill someone else's processes."""
import subprocess, os, json, time, fcntl, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def query():
 rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
 apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True)
 busy={r.split(",")[0].strip() for r in apps.splitlines() if "," in r}
 g=[]
 for line in rows.splitlines():
  index,uuid,mem,util=[x.strip() for x in line.split(",")]
  g.append(dict(index=int(index),uuid=uuid,memory_mib=int(mem),utilization=int(util),busy=uuid in busy))
 return g
def acquire(command):
 log=ROOT/"results/gpu_guard.jsonl"
 while True:
  state=query()
  with log.open("a") as f:f.write(json.dumps({"time":time.time(),"event":"poll","gpus":state})+"\n")
  for gpu in state:
   if gpu["busy"] or gpu["memory_mib"]>100 or gpu["utilization"]>0:continue
   lock=open("/tmp/mmip-week9-gpu-"+gpu["uuid"]+".lock","w")
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lock.close();continue
   time.sleep(3)
   current=next(x for x in query() if x["uuid"]==gpu["uuid"])
   if current["busy"] or current["memory_mib"]>100 or current["utilization"]>0:lock.close();continue
   env=os.environ.copy()
   env.update(CUDA_VISIBLE_DEVICES=gpu["uuid"],OMP_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",MMIP_GPU_UUID=gpu["uuid"],MMIP_GPU_INDEX=str(gpu["index"]))
   with log.open("a") as f:f.write(json.dumps({"time":time.time(),"event":"acquired","gpu":gpu,"command":command})+"\n")
   process=subprocess.Popen(command,env=env,start_new_session=True)
   # Cooperatively yield if another job arrives on this card.
   import signal
   conflict=False
   while process.poll() is None:
    time.sleep(5)
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True)
    for line in apps.splitlines():
     if "," not in line:continue
     uuid,pid=[x.strip() for x in line.split(",")]
     if uuid==gpu["uuid"]:
      try:ours=os.getpgid(int(pid))==process.pid
      except ProcessLookupError:continue
      if not ours:
       with log.open("a") as f:f.write(json.dumps({"time":time.time(),"event":"yield_to_other_job","pid":pid})+"\n")
       os.killpg(process.pid,signal.SIGTERM);conflict=True;break
    if conflict:break
   rc=process.wait()
   with log.open("a") as f:f.write(json.dumps({"time":time.time(),"event":"released","returncode":rc,"conflict":conflict})+"\n")
   lock.close()
   if conflict:break
   return rc
  print("No uncontested idle GPU available; retrying in 60 seconds.",flush=True)
  time.sleep(60)
if __name__=="__main__":sys.exit(acquire(sys.argv[1:]))
