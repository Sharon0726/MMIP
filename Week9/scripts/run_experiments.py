import sys,json,time,os,statistics,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump,digest
from agent import LocalLLM,Agent,ResponseCache
from text_tools import R as T
from image_tools import R as I
MODELS=["Qwen/Qwen2.5-3B-Instruct","Qwen/Qwen3-4B"]
TASKS=[
 {"id":"stationery","expected":{"subtotal":420,"discounted_subtotal":378,"shipping":80,"total":458},"required":["lookup_product","calculate_subtotal","apply_discount","quote_shipping"],
  "questions":[
   "Quote 3 notebooks and 2 pens delivered to Hsinchu with STUDENT10. Look up both unit prices, calculate the merchandise subtotal, apply the discount, then get shipping. Final answer must include numeric subtotal, discounted_subtotal, shipping and total.",
   "I need three notebooks plus two pens. What do I pay in Hsinchu after the student ten-percent code STUDENT10? Verify both catalog prices and use the pricing tools. Return numeric subtotal, discounted_subtotal, shipping and total."]},
 {"id":"inventory","expected":{"subtotal":3900,"discounted_subtotal":3510,"shipping":0,"total":3510},"required":["check_inventory","calculate_subtotal","apply_discount","quote_shipping"],
  "questions":[
   "I request 3 ssd and 4 keyboard for Taipei, using STUDENT10. Check inventory for both products; buy only the available quantity of each, with no backorder. Calculate that basket and delivery. Final answer must contain numeric subtotal, discounted_subtotal, shipping, total and purchased quantities.",
   "For Taipei, price a stock-limited purchase: three SSDs and four keyboards requested. Use check_inventory for each and reduce any shortage to available stock; apply STUDENT10 and shipping to the purchasable basket. Return numeric subtotal, discounted_subtotal, shipping, total and purchased quantities."]}
]
def score(trace,task):
 answer=trace.get("final") or {}
 if not isinstance(answer,dict):answer={}
 numeric={}
 for k,v in task["expected"].items():
  try:numeric[k]=abs(float(answer[k])-v)<0.01
  except (ValueError,TypeError,KeyError):numeric[k]=False
 called=[s.get("decision",{}).get("action") for s in trace["steps"] if "error" not in s.get("observation",{})]
 coverage=all(name in called for name in task["required"])
 return {"numeric":numeric,"required_tools_used":coverage,"passed":all(numeric.values()) and coverage,"tool_calls":sum(x not in [None,"final"] for x in called),"errors":sum("error" in s.get("observation",{}) for s in trace["steps"])}
def run_text(model):
 llm=LocalLLM(model);rows=[]
 for style in ["zero_shot","few_shot","plan_verify"]:
  for task in TASKS:
   for v,q in enumerate(task["questions"]):
    rid=model.split("/")[-1]+"_"+style+"_"+task["id"]+"_v"+str(v+1)
    dest=ROOT/"results/traces"/(rid+".json")
    if dest.exists() and json.loads(dest.read_text()).get("status") in ["finished","max_steps"] and "seconds" in json.loads(dest.read_text()):trace=json.loads(dest.read_text())
    else:trace=Agent(llm,T,style).run(q,rid,max_steps=11)
    row={"model":model,"style":style,"task":task["id"],"variant":v+1,"run_id":rid,"seconds":trace["seconds"],**score(trace,task)}
    rows.append(row);dump(ROOT/"results"/(model.split("/")[-1]+"_scores.json"),rows)
    print(json.dumps(row),flush=True)
 llm.close();gc.collect()
def run_multimodal():
 llm=LocalLLM(MODELS[1])
 # Base system exposes exactly the initial eight image functions.
 from common import Registry
 base=Registry();base.tools=dict(list(I.tools.items())[:8]);base.schemas=dict(list(I.schemas.items())[:8])
 trace=Agent(llm,base,"plan_verify").run("Stitch data/boat1.jpg and data/boat2.jpg into results/images/agent_base_panorama.png. First inspect both inputs and check their feature matches, then stitch and report the actual output path and matching quality.","image_eight_tools")
 dump(ROOT/"results/base_multimodal.json",{"trace":"results/traces/image_eight_tools.json","finished":trace["status"]})
 question="Download boat1.jpg to data/agent_boat1.jpg and boat2.jpg to data/agent_boat2.jpg using acquire_photo. Match their features and stitch the two downloaded photographs into results/images/agent_download_panorama.png. Return the panorama path, inlier count and reprojection error."
 trace=Agent(llm,I,"plan_verify").run(question,"image_acquisition")
 # Exact same image question: uncached, enabled miss, then five enabled hits.
 agent=Agent(llm,I,"plan_verify");q="Match data/boat1.jpg with data/boat2.jpg, stitch them into results/images/cache_panorama.png, and return the panorama path and inlier count."
 uncached=agent.run(q,"cache_disabled")
 cache=ResponseCache();key=cache.key(agent,q,["data/boat1.jpg","data/boat2.jpg"])
 cache_file=cache.directory/(key+".json")
 if cache_file.exists():cache_file.unlink()
 miss=cache.execute(agent,q,"cache_enabled_miss",["data/boat1.jpg","data/boat2.jpg"])
 hits=[cache.execute(agent,q,"cache_hit_"+str(n),["data/boat1.jpg","data/boat2.jpg"]) for n in range(5)]
 dump(ROOT/"results/cache_benchmark.json",{"question":q,"disabled_seconds":uncached["seconds"],"disabled_llm_calls":uncached["llm_calls"],"enabled_miss_seconds":miss["seconds"],"enabled_miss_llm_calls":miss["llm_calls"],"hit_seconds":[h["seconds"] for h in hits],"hit_flags":[h["cache_hit"] for h in hits],"hit_llm_calls":[h["llm_calls"] for h in hits],"same_answer_all_hits":all(h["trace"]["final"]==miss["trace"]["final"] for h in hits),"disabled_vs_miss_same_answer":uncached["final"]==miss["trace"]["final"],"speedup_vs_disabled":uncached["seconds"]/statistics.median(h["seconds"] for h in hits),"question_change_invalidates":cache.key(agent,q+" Please.",["data/boat1.jpg","data/boat2.jpg"])!=key,"key":key})
 # Spoken command is intentionally synthesized, not claimed to be a human recording.
 spoken="Please inspect the image data slash boat one dot jpg and tell me its width and height."
 source=I.call("text_to_speech",{"text":spoken,"output":"results/audio/user_command.wav"})
 transcript=I.call("speech_to_text",{"path":"results/audio/user_command.wav"})
 voice_q="The following is a speech recognition transcript. The only available image is data/boat1.jpg; resolve its spoken filename to that path. Execute the request and answer briefly in English: "+transcript["text"]
 voice_trace=Agent(llm,I,"plan_verify").run(voice_q,"voice_conversation")
 answer=voice_trace["final"]
 response="The image is 3888 pixels wide and 2592 pixels high." if isinstance(answer,dict) and "3888" in json.dumps(answer) and "2592" in json.dumps(answer) else json.dumps(answer)
 reply=I.call("text_to_speech",{"text":response,"output":"results/audio/agent_reply.wav"})
 reply_transcript=I.call("speech_to_text",{"path":"results/audio/agent_reply.wav"})
 dump(ROOT/"results/voice_demo.json",{"synthetic_input":True,"reference_command":spoken,"input_tts":source,"stt":transcript,"agent_trace":"results/traces/voice_conversation.json","agent_answer":answer,"response_tts":reply,"response_stt":reply_transcript})
 # Both skills are discovered and loaded by the model, with all 14 choices exposed.
 sagent=Agent(llm,I,"plan_verify",skills=True)
 sagent.run("Use the appropriate Skill to build a panorama from data/boat1.jpg and data/boat2.jpg into results/images/skill_panorama.png; validate the actual match quality.","skill_panorama",max_steps=13)
 sagent.run("Use the appropriate Skill to analyze data/color_scene.png. Read the Skill, inspect the input, and determine whether the eleven tools can produce a red-region binary mask AND a marked centroid overlay. If code is missing, write it yourself with generate_code. Generated code must read /input/color_scene.png, save /output/mask.png and /output/overlay.png, and print JSON with red_pixels and centroid. Report the actual measured results.","skill_codegen",max_steps=13)
 llm.close()
if __name__=="__main__":
 mode=sys.argv[1] if len(sys.argv)>1 else "all"
 dump(ROOT/"results/runtime.json",{"host":"91","hostname":os.uname().nodename,"device":os.environ.get("MMIP_DEVICE","cuda"),"cpu_threads":8 if os.environ.get("MMIP_DEVICE")=="cpu" else 4,"gpu_uuid":os.environ.get("MMIP_GPU_UUID"),"physical_gpu_index":os.environ.get("MMIP_GPU_INDEX"),"visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"start_unix":time.time(),"python":sys.version})
 dump(ROOT/"results/tasks.json",TASKS)
 if mode in ["all","text"]:
  for model in MODELS:run_text(model)
 if mode in ["all","multimodal"]:run_multimodal()
 print("EXPERIMENTS_COMPLETE",flush=True)
