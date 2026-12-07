"""Real Qwen3 Skill/code-generation supplement on 161; frozen 91 results stay untouched."""
import os,sys,json,time,socket,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump
from agent import LocalLLM
from native_agent import NativeAgent
from image_tools import R
run_id="skill_codegen_161_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
print("SKILL_161_START",run_id,flush=True)
contract={"calls":[{"name":"skill:image-quality-audit"},{"name":"inspect_image","arguments":{"path":"data/color_scene.png"}},{"name":"generate_code"}],"generated_outputs":["mask.png","overlay.png"],"validate_mask_centroid":True}
question="""Read load_image_quality_skill first and observe its instructions. Then inspect data/color_scene.png. Use the Skill and your own generated Python to implement the missing red-region binary mask and marked centroid overlay. Previous attempts failed indentation, sandbox paths, JSON serialization, pixel counts and centroid marking; correct those issues. Write a short complete script with consistent 4-space indentation. Read exactly /input/color_scene.png. Use both HSV red hue ranges. Save exactly /output/mask.png and /output/overlay.png. red_pixels means number of nonzero pixels, not the sum of 0/255 mask values. Report the centroid as unrounded floating-point [x,y], not [row,column]. Draw a small contrasting GREEN or WHITE cross/circle at the rounded centroid on a copy of the original BGR image. Handle an empty mask without division by zero. Print json.dumps with ordinary Python int, float and list values. Derive all measurements from the actual image; do not hardcode values. If execution or completion validation fails, repair the generated program using generate_code. Do not substitute TTS for code repair. Finish with actual measured values and output paths after successful execution. All fourteen actions remain available."""
llm=LocalLLM("Qwen/Qwen3-4B")
runtime={"run_id":run_id,"host":"161","hostname":socket.gethostname(),"account":"shinyi","device":llm.device,"dtype":str(llm.dtype),"visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"gpu_uuid":os.environ.get("MMIP_GPU_UUID"),"visible_device_count":llm.torch.cuda.device_count(),"gpu_name":llm.torch.cuda.get_device_name(0),"torch":llm.torch.__version__,"cuda":llm.torch.version.cuda,"model_revision":llm.revision,"start_unix":time.time(),"guard_log":"results/gpu_guard_161.jsonl","display_policy":"results/gdm_baseline_161.json","comparison_note":"Independent functional repair; not part of the 24 frozen CPU comparisons on 91."}
dump(ROOT/"results/runtime_161.json",runtime)
dump(ROOT/"results"/("runtime_"+run_id+".json"),runtime)
try:
 trace=NativeAgent(llm,R,"plan_verify",skills=True,completion_contract=contract).run(question,run_id,max_steps=12)
finally:llm.close()
dump(ROOT/"results/skill_codegen_selection.json",{"trace":run_id,"original_trace":"skill_codegen","paused_trace":"skill_codegen_checked","host":"161","purpose":"Real separately named GPU repair after preserved CPU failures; no comparison scores overwritten."})
print("SKILL_161_COMPLETE",run_id,trace["status"],trace.get("completion_verified",False),flush=True)
sys.exit(0 if trace.get("completion_verified") else 2)
