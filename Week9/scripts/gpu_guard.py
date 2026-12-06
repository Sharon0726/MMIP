"""Acquire one verified idle GPU; telemetry failures always defer execution."""
import subprocess, os, json, time, fcntl, sys, signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class TelemetryError(RuntimeError):pass
def smi(fields):
 try:
  result=subprocess.run(["nvidia-smi",fields,"--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=15,check=True)
 except (OSError,subprocess.SubprocessError) as e:
  detail=(getattr(e,"stdout","") or "")+(getattr(e,"stderr","") or "")
  if isinstance(detail,bytes):detail=detail.decode(errors="replace")
  raise TelemetryError(str(e)+": "+detail.strip()[:700]) from e
 return result.stdout
def process_records():
 records=[]
 for row in smi("--query-compute-apps=gpu_uuid,pid").splitlines():
  if not row.strip():continue
  parts=[x.strip() for x in row.split(",")]
  if len(parts)!=2 or not parts[0].startswith("GPU-") or not parts[1].isdigit():
   raise TelemetryError("Malformed GPU process telemetry")
  records.append((parts[0],int(parts[1])))
 return records
def query():
 rows=smi("--query-gpu=index,uuid,memory.used,utilization.gpu")
 busy={uuid for uuid,pid in process_records()}
 result=[]
 try:
  for row in rows.splitlines():
   index,uuid,mem,util=[x.strip() for x in row.split(",")]
   if not uuid.startswith("GPU-"):raise ValueError("Invalid UUID")
   gpu=dict(index=int(index),uuid=uuid,memory_mib=int(mem),utilization=int(util),busy=uuid in busy)
   if gpu["memory_mib"]<0 or not 0<=gpu["utilization"]<=100:raise ValueError("Invalid readings")
   result.append(gpu)
 except ValueError as e:raise TelemetryError("Invalid GPU telemetry: "+str(e)) from e
 if not result:raise TelemetryError("No GPU telemetry returned")
 return result
def idle(gpu):return not gpu["busy"] and gpu["memory_mib"]<=100 and gpu["utilization"]==0
def record(event,**fields):
 path=ROOT/"results/gpu_guard.jsonl";path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("a") as f:f.write(json.dumps({"time":time.time(),"event":event,**fields})+"\n")
def stop_owned(process):
 """Only the session/process group started by this guard may be signalled."""
 if process.poll() is None:
  try:os.killpg(process.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 try:return process.wait(timeout=15)
 except subprocess.TimeoutExpired:
  try:os.killpg(process.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  return process.wait()
def acquire(command):
 while True:
  try:state=query()
  except TelemetryError as e:
   record("telemetry_unavailable",stage="poll",error=str(e))
   print("GPU status unavailable; no job started. Retrying in 60 seconds.",flush=True)
   time.sleep(60);continue
  record("poll",gpus=state)
  for gpu in state:
   if not idle(gpu):continue
   with open("/tmp/mmip-week9-gpu-"+gpu["uuid"]+".lock","w") as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    time.sleep(3)
    try:
     current=next((x for x in query() if x["uuid"]==gpu["uuid"]),None)
     if current is None:raise TelemetryError("Selected GPU disappeared")
    except TelemetryError as e:
     record("telemetry_unavailable",stage="recheck",error=str(e));break
    if not idle(current):continue
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu["uuid"],OMP_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",MMIP_GPU_UUID=gpu["uuid"],MMIP_GPU_INDEX=str(gpu["index"]))
    record("acquired",gpu=current,command=command)
    process=subprocess.Popen(command,env=env,start_new_session=True)
    retry=False
    while process.poll() is None:
     time.sleep(5)
     if process.poll() is not None:break
     try:
      records=process_records()
      for uuid,pid in records:
       if uuid!=gpu["uuid"]:continue
       try:ours=os.getpgid(pid)==process.pid
       except ProcessLookupError:continue
       if not ours:
        record("yield_to_other_job",pid=pid)
        stop_owned(process);retry=True;break
     except TelemetryError as e:
      record("telemetry_unavailable",stage="running",error=str(e))
      stop_owned(process);retry=True
     if retry:break
    rc=process.wait()
    record("released",returncode=rc,retry=retry)
    if retry:break
    return rc
  print("No verified uncontested idle GPU; retrying in 60 seconds.",flush=True)
  time.sleep(60)
if __name__=="__main__":sys.exit(acquire(sys.argv[1:]))
