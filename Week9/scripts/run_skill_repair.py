"""Separately named Skill repair after observed semantic failures; all inference on 91."""
import os,sys,json,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump
from agent import LocalLLM
from native_agent import NativeAgent
from image_tools import R
contract={"calls":[{"name":"skill:image-quality-audit"},{"name":"inspect_image","arguments":{"path":"data/color_scene.png"}},{"name":"generate_code"}],"generated_outputs":["mask.png","overlay.png"],"validate_mask_centroid":True}
question="""Read load_image_quality_skill first, then inspect data/color_scene.png and use the Skill to implement the missing red segmentation and centroid overlay operation with generate_code. Prior attempt produced a correct-looking mask but failed: stdout was Python repr, centroid was (row,column), and overlay had no actual centroid marker. Correct all three issues in generated Python. Read /input/color_scene.png. Use both red HSV hue ranges per the Skill. Save /output/mask.png and /output/overlay.png; retain the original BGR image and draw a small contrasting cross or circle at the measured centroid. Centroid means (x,y), not (row,column). Use json.dumps with ordinary Python int/float/list values to print valid JSON containing red_pixels and centroid. Calculate values from the input, never hardcode measurements. If generated execution or validation fails, repair the Python via generate_code. A spoken response does not repair a program. After actual execution, give a concise final answer with measured values. All fourteen actions remain available."""
llm=LocalLLM("Qwen/Qwen3-4B")
trace=NativeAgent(llm,R,"plan_verify",skills=True,completion_contract=contract).run(question,"skill_codegen_checked",max_steps=12)
llm.close()
dump(ROOT/"results/skill_codegen_selection.json",{"trace":"skill_codegen_checked","original_trace":"skill_codegen","purpose":"Separately named repair with observed semantic validation feedback; not part of frozen text comparison."})
verification=subprocess.run([sys.executable,str(ROOT/"scripts/verify_results.py")],cwd=ROOT)
subprocess.run([sys.executable,str(ROOT/"scripts/build_report.py")],cwd=ROOT,check=True)
p=ROOT.parent/"progress.json";state=json.loads(p.read_text());state["verification_exit"]=verification.returncode;state["status"]="all evidence verified; report review and final GitHub upload pending" if verification.returncode==0 else "Skill repair finished; verification needs review";dump(p,state)
print("SKILL_REPAIR_COMPLETE",verification.returncode,flush=True)
