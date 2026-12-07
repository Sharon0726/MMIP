"""Check observable artifacts; comparison failures remain honest experimental results."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump
import cv2,numpy as np
def load(p):return json.loads((ROOT/p).read_text())
def trace(name):return load("results/traces/"+name+".json")
def actions(t):return [s.get("decision",{}).get("action") for s in t["steps"]]
checks={};details={}
try:
 rows=load("results/Qwen2.5-3B-Instruct_scores.json")+load("results/Qwen3-4B_scores.json")
 checks["24_text_runs"]=len(rows)==24
 checks["six_model_prompt_cells"]=len({(r["model"],r["style"]) for r in rows})==6
 checks["both_tasks_have_success"]=all(any(r["task"]==task and r["passed"] for r in rows) for task in ["stationery","inventory"])
 calls=load("results/text_function_calls.json")
 checks["five_functions_executed"]=len({r["function"] for r in calls})==5
 checks["each_task_has_two_phrasings"]=all(len({r["variant"] for r in rows if r["task"]==t})==2 for t in ["stationery","inventory"])
 base=trace("image_eight_tools")
 checks["base_exposes_eight_functions"]=len(base["menu"])==8
 checks["base_agent_stitches"]=any(s.get("decision",{}).get("action")=="stitch_images" and s.get("observation",{}).get("inliers",0)>=8 for s in base["steps"])
 acquire=trace("image_acquisition")
 checks["online_acquisition_completion_verified"]=acquire.get("completion_verified",False)
 checks["online_acquisition_and_processing"]=actions(acquire).count("acquire_photo")>=2 and "stitch_images" in actions(acquire) and acquire["status"]=="finished"
 cache=load("results/cache_benchmark.json")
 checks["cache_five_hits"]=all(cache["hit_flags"]) and cache["hit_llm_calls"]==[0]*5
 checks["cache_preserves_answer"]=cache["same_answer_all_hits"]
 checks["cache_faster"]=cache["speedup_vs_disabled"]>1
 checks["cache_key_invalidates"]=cache["question_change_invalidates"]
 voice=load("results/voice_demo.json")
 checks["speech_roundtrip"]=len(voice["stt"]["text"])>10 and voice["response_tts"]["seconds"]>1 and len(voice["response_stt"]["text"])>5
 checks["voice_agent_uses_tool"]="inspect_image" in actions(trace("voice_conversation"))
 checks["voice_answer_matches_actual_image"]=voice.get("completion_verified",False) and "3888" in json.dumps(voice["agent_answer"]) and "2592" in json.dumps(voice["agent_answer"])
 selection=load("results/skill_codegen_selection.json") if (ROOT/"results/skill_codegen_selection.json").exists() else {"trace":"skill_codegen"}
 st=trace("skill_panorama");cg=trace(selection["trace"])
 details["selected_codegen_trace"]=selection["trace"]
 checks["codegen_completion_verified"]=cg.get("completion_verified",False)
 checks["two_skills_used"]="skill:panorama-workflow" in actions(st) and "skill:image-quality-audit" in actions(cg)
 checks["fourteen_choices_each_step"]=all(len(s["available_actions"])==14 for t in [st,cg] for s in t["steps"])
 checks["code_generated_after_skill"]=actions(cg).index("skill:image-quality-audit")<actions(cg).index("generate_code")
 skill_step=next(s for s in cg["steps"] if s.get("decision",{}).get("action")=="skill:image-quality-audit")
 code_step=next(s for s in cg["steps"] if s.get("decision",{}).get("action")=="generate_code" and s.get("observation",{}).get("returncode")==0)
 checks["skill_observed_in_prior_model_turn"]=skill_step.get("model_turn",skill_step["step"])<code_step.get("model_turn",code_step["step"])
 generations=[s["observation"] for s in cg["steps"] if s.get("decision",{}).get("action")=="generate_code" and s.get("observation",{}).get("returncode")==0]
 checks["generated_program_executed"]=len(generations)>0
 gen=generations[-1];folder=(ROOT/gen["program"]).parent
 mask=cv2.imread(str(folder/"mask.png"),0);reference=cv2.imread(str(ROOT/"results/images/red_mask_reference.png"),0)
 m=mask>0;r=reference>0
 iou=float(np.logical_and(m,r).sum()/np.logical_or(m,r).sum())
 yy,xx=np.where(m)
 details["generated_mask"]={"iou":iou,"red_pixels":int(m.sum()),"centroid":[float(xx.mean()),float(yy.mean())],"folder":str(folder.relative_to(ROOT))}
 checks["generated_mask_correct"]=iou==1.0 and int(m.sum())==8000
 overlay=cv2.imread(str(folder/"overlay.png"))
 checks["generated_overlay_exists"]=overlay is not None
 try:
  stdout=gen["stdout"];reported=json.JSONDecoder().raw_decode(stdout[stdout.index("{"):])[0]
  checks["generated_json_measurements_correct"]=reported["red_pixels"]==int(m.sum()) and np.allclose(reported["centroid"],[float(xx.mean()),float(yy.mean())],atol=0.01)
  details["generated_reported_measurements"]=reported
 except (ValueError,KeyError,TypeError):checks["generated_json_measurements_correct"]=False
 if overlay is not None and overlay.shape[:2]==m.shape:
  # The rectangular synthetic red region is flat; a localized contrasting marker
  # must be visible around its measured centroid, not merely a recolored region.
  dominant=np.median(overlay[m].astype(float),axis=0)
  contrast=np.linalg.norm(overlay.astype(float)-dominant,axis=2)>50
  cx,cy=round(float(xx.mean())),round(float(yy.mean()))
  local=contrast[max(0,cy-8):cy+9,max(0,cx-8):cx+9]
  checks["generated_centroid_marker_visible"]=bool(local.any()) and float(contrast[m].mean())<0.15
 else:checks["generated_centroid_marker_visible"]=False
 checks["cpu_checks_pass"]=all(v for v in load("results/cpu_checks.json").values() if isinstance(v,bool))
 runtime=load("results/runtime.json")
 checks["at_most_one_gpu"]=(runtime.get("device")=="cpu" and runtime["visible_devices"]=="") or (runtime["visible_devices"].startswith("GPU-") and "," not in runtime["visible_devices"])
 details["text_successes"]=sum(r["passed"] for r in rows)
 if (ROOT/"results/runtime_161.json").exists():
  import hashlib
  migrated=load("results/migration_161.json");supp=load("results/runtime_161.json")
  checks["frozen_comparison_unchanged"]=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in migrated["frozen_evidence_sha256"].items())
  checks["supplemental_exactly_one_gpu"]=supp["visible_device_count"]==1 and supp["visible_devices"]==supp["gpu_uuid"] and supp["gpu_uuid"].startswith("GPU-") and "," not in supp["visible_devices"]
  checks["environment_161_passed"]=load("results/environment_161_checks.json")["passed"]
  events=[json.loads(line) for line in (ROOT/"results/gpu_guard_161.jsonl").read_text().splitlines() if line.strip()]
  acquired=[e for e in events if e["event"]=="acquired" and e["gpu"]["uuid"]==supp["gpu_uuid"]]
  checks["supplemental_gpu_initially_idle"]=bool(acquired) and not acquired[-1]["gpu"]["busy"] and acquired[-1]["gpu"]["utilization"]==0 and acquired[-1]["gpu"]["memory_mib"]<=100
  released=[e for e in events if e["event"]=="released"]
  checks["supplemental_gpu_released"]=bool(released) and released[-1]["returncode"]==0 and not released[-1]["retry"]
  details["supplemental_runtime"]=supp
except Exception as e:
 checks["all_evidence_available"]=False;details["exception"]=repr(e)
dump(ROOT/"results/verification.json",{"checks":checks,"details":details,"passed":bool(checks) and all(checks.values())})
print(json.dumps({"checks":checks,"details":details},indent=2))
sys.exit(0 if bool(checks) and all(checks.values()) else 2)
