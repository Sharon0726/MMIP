"""CPU-only follower: build final evidence after the queued GPU runner finishes."""
import os,time,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
log=root.parent/"work/experiments.log"
progress=root.parent/"progress.json"
while True:
 text=log.read_text(errors="replace") if log.exists() else ""
 if "EXPERIMENTS_COMPLETE" in text:
  result=subprocess.run([sys.executable,str(root/"scripts/verify_results.py")],cwd=root)
  subprocess.run([sys.executable,str(root/"scripts/build_report.py")],cwd=root,check=True)
  state=json.loads(progress.read_text())
  state["status"]="results validated; final GitHub upload pending" if result.returncode==0 else "experiments finished; verification needs review"
  state["verification_exit"]=result.returncode
  progress.write_text(json.dumps(state,ensure_ascii=False,indent=2))
  if result.returncode==0:
   p=root/"README.md";s=p.read_text()
   old="**目前狀態：程式與 CPU 檢查完成，正式 GPU 模型實驗等待閒置顯卡。結果尚未全部完成；自動追蹤持續至驗證與上傳完成。**"
   s="\n".join("**程式與全部實驗已完成，結果驗證通過。期末構想表單由使用者自行完成，本任務已跳過。**" if line.startswith("**目前狀態：") else line for line in s.split("\n"))
   p.write_text(s)
  print(state["status"],flush=True);break
 time.sleep(30)
