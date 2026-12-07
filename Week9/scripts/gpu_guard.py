"""Acquire one independently verified idle GPU; never use an unreadable device."""
import subprocess, os, json, time, fcntl, sys, signal, pwd, socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ACTIVE_CHILD=None
class TelemetryError(RuntimeError):pass
def smi(fields):
 try:
  result=subprocess.run(["nvidia-smi",fields,"--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=15,check=True)
 except (OSError,subprocess.SubprocessError) as e:
  raise TelemetryError(str(e)) from e
 return result.stdout
def inventory():
 result=[]
 for path in sorted(Path("/proc/driver/nvidia/gpus").glob("*/information")):
  fields={line.split(":",1)[0].strip():line.split(":",1)[1].strip() for line in path.read_text().splitlines() if ":" in line}
  result.append({"pci":path.parent.name,"uuid":fields["GPU UUID"],"index":int(fields["Device Minor"])})
 if not result:raise TelemetryError("No driver device inventory")
 return result
def matches_pinned_display(process,expected,observed):
 return (observed=={k:expected[k] for k in ["uid","owner","argv0","start_ticks"]}
         and expected["owner"]=="gdm" and expected["argv0"] in {"/usr/lib/xorg/Xorg","/usr/bin/gnome-shell"}
         and 0<=process.usedGpuMemory<=expected["max_memory_mib"]*1024**2)
def display_baseline(process,device_uuid=None):
 """Keep the original tiny-GDM rule; optionally pin an audited host-specific greeter."""
 try:
  p=Path("/proc")/str(process.pid);uid=p.stat().st_uid;owner=pwd.getpwuid(uid).pw_name
  if (p/"comm").read_text().strip()=="Xorg" and owner=="gdm" and 0<=process.usedGpuMemory<=16*1024**2:return True
  policy_path=os.environ.get("MMIP_DISPLAY_POLICY")
  if not policy_path:return False
  policy=json.loads(Path(policy_path).read_text())
  if policy["hostname"]!=socket.gethostname() or policy.get("gpu_uuid")!=device_uuid:return False
  expected=policy["processes"].get(str(process.pid))
  if not expected:return False
  observed={"uid":uid,"owner":owner,"argv0":(p/"cmdline").read_bytes().split(b"\0")[0].decode(),"start_ticks":(p/"stat").read_text().split()[21]}
  return matches_pinned_display(process,expected,observed)
 except (OSError,KeyError,ValueError):return False
def records_for_handle(n,handle):
 compute=[(n.nvmlDeviceGetUUID(handle),p.pid) for p in n.nvmlDeviceGetComputeRunningProcesses(handle)]
 graphics=[(n.nvmlDeviceGetUUID(handle),p.pid) for p in n.nvmlDeviceGetGraphicsRunningProcesses(handle) if not display_baseline(p,n.nvmlDeviceGetUUID(handle))]
 return sorted(set(compute+graphics))
def process_records(gpu):
 import pynvml as n
 try:
  n.nvmlInit()
  try:
   h=n.nvmlDeviceGetHandleByPciBusId(gpu["pci"])
   if n.nvmlDeviceGetUUID(h)!=gpu["uuid"]:raise TelemetryError("GPU identity changed")
   return records_for_handle(n,h)
  finally:n.nvmlShutdown()
 except n.NVMLError as e:raise TelemetryError("Selected GPU unreadable: "+str(e)) from e
def query():
 import pynvml as n
 result=[];errors=[]
 try:
  n.nvmlInit()
  try:
   for device in inventory():
    try:
     h=n.nvmlDeviceGetHandleByPciBusId(device["pci"])
     if n.nvmlDeviceGetUUID(h)!=device["uuid"]:raise TelemetryError("GPU identity changed")
     # v2 separates driver-reserved VRAM from memory actually in use.
     memory=n.nvmlDeviceGetMemoryInfo(h,version=n.nvmlMemory_v2)
     utilization=n.nvmlDeviceGetUtilizationRates(h).gpu
     if memory.used<0 or not 0<=utilization<=100:raise TelemetryError("Invalid GPU reading")
     processes=records_for_handle(n,h)
     result.append({**device,"memory_mib":memory.used//1048576,"reserved_mib":memory.reserved//1048576,"utilization":utilization,"busy":bool(processes),"process_pids":[p for _,p in processes],"source":"NVML per PCI device"})
    except (n.NVMLError,TelemetryError) as e:errors.append({"pci":device["pci"],"uuid":device["uuid"],"error":str(e)})
  finally:n.nvmlShutdown()
 except n.NVMLError as e:raise TelemetryError("NVML unavailable: "+str(e)) from e
 if errors:record("unavailable_devices",devices=errors)
 if not result:raise TelemetryError("No independently readable GPU")
 return result
def idle(gpu):return not gpu["busy"] and gpu["memory_mib"]<=100 and gpu["utilization"]==0
def record(event,**fields):
 path=ROOT/"results"/os.environ.get("MMIP_GUARD_LOG","gpu_guard.jsonl");path.parent.mkdir(parents=True,exist_ok=True)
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
 global ACTIVE_CHILD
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
    ACTIVE_CHILD=process
    retry=False
    while process.poll() is None:
     time.sleep(5)
     if process.poll() is not None:break
     try:
      records=process_records(gpu)
      record("monitor",gpu_uuid=gpu["uuid"],process_pids=[pid for uuid,pid in records])
      for uuid,pid in records:
       if uuid!=gpu["uuid"]:continue
       try:ours=os.getpgid(pid)==process.pid
       except ProcessLookupError:continue
       except PermissionError:ours=False
       if not ours:
        record("yield_to_other_job",pid=pid)
        stop_owned(process);retry=True;break
     except TelemetryError as e:
      record("telemetry_unavailable",stage="running",error=str(e))
      stop_owned(process);retry=True
     if retry:break
    rc=process.wait()
    ACTIVE_CHILD=None
    record("released",returncode=rc,retry=retry)
    if retry:break
    return rc
  print("No verified uncontested idle GPU; retrying in 60 seconds.",flush=True)
  time.sleep(60)
def main(command):
 def interrupted(signum,frame):raise SystemExit(128+signum)
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:return acquire(command)
 finally:
  if ACTIVE_CHILD is not None and ACTIVE_CHILD.poll() is None:
   stop_owned(ACTIVE_CHILD)
   record("guard_interrupted_owned_child_stopped",pid=ACTIVE_CHILD.pid)
if __name__=="__main__":sys.exit(main(sys.argv[1:]))
