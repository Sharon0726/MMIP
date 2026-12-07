"""Supplemental verified workflows; preserves the frozen 24-run comparison."""
import sys,json,os,time,statistics,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump
from agent import LocalLLM,ResponseCache
from native_agent import NativeAgent as Agent
from image_tools import R
def phase(name):print("RECOVERY_PHASE",name,flush=True)
llm=LocalLLM("Qwen/Qwen3-4B")
phase("online_acquisition")
contract={"calls":[{"name":"acquire_photo","arguments":{"name":"boat1.jpg"}},{"name":"acquire_photo","arguments":{"name":"boat2.jpg"}},{"name":"match_features"},{"name":"stitch_images"}],"files":["data/agent_boat1.jpg","data/agent_boat2.jpg","results/images/agent_download_panorama.png"],"answer_includes":["results/images/agent_download_panorama.png"],"answer_from_tools":[{"name":"stitch_images","fields":["inliers"]}]}
q="Download boat1.jpg to data/agent_boat1.jpg and boat2.jpg to data/agent_boat2.jpg using acquire_photo. Match their features and stitch the two downloaded photographs into results/images/agent_download_panorama.png. Return the actual panorama path, inlier count and reprojection error from observations."
Agent(llm,R,"plan_verify",completion_contract=contract).run(q,"image_acquisition",max_steps=18)
phase("cache")
contract={"calls":[{"name":"match_features"},{"name":"stitch_images"}],"files":["results/images/cache_panorama.png"],"answer_includes":["results/images/cache_panorama.png"],"answer_from_tools":[{"name":"stitch_images","fields":["inliers"]}]}
agent=Agent(llm,R,"plan_verify",completion_contract=contract)
q="Match data/boat1.jpg with data/boat2.jpg, stitch them into results/images/cache_panorama.png, and return the actual panorama path and inlier count."
uncached=agent.run(q,"cache_disabled",max_steps=18)
cache=ResponseCache();inputs=["data/boat1.jpg","data/boat2.jpg"]
key=cache.key(agent,q,inputs);p=cache.directory/(key+".json")
if p.exists():p.unlink()
miss=cache.execute(agent,q,"cache_enabled_miss",inputs)
hits=[cache.execute(agent,q,"cache_hit_"+str(n),inputs) for n in range(5)]
dump(ROOT/"results/cache_benchmark.json",{"question":q,"completion_contract":contract,"disabled_seconds":uncached["seconds"],"disabled_llm_calls":uncached["llm_calls"],"enabled_miss_seconds":miss["seconds"],"enabled_miss_llm_calls":miss["llm_calls"],"hit_seconds":[h["seconds"] for h in hits],"hit_flags":[h["cache_hit"] for h in hits],"hit_llm_calls":[h["llm_calls"] for h in hits],"same_answer_all_hits":all(h["trace"]["final"]==miss["trace"]["final"] for h in hits),"disabled_vs_miss_same_answer":uncached["final"]==miss["trace"]["final"],"speedup_vs_disabled":uncached["seconds"]/statistics.median(h["seconds"] for h in hits),"question_change_invalidates":cache.key(agent,q+" Please.",inputs)!=key,"key":key,"recovery_note":"Original failed non-cache runs retained in results/multimodal_v2_attempt."})
phase("voice")
spoken="Please inspect the image data slash boat one dot jpg and tell me its width and height."
source=R.call("text_to_speech",{"text":spoken,"output":"results/audio/user_command.wav"})
transcript=R.call("speech_to_text",{"path":"results/audio/user_command.wav"})
q="The following is a speech recognition transcript. The only available image is data/boat1.jpg; resolve its spoken filename to that path. Execute the request and answer briefly in English: "+transcript["text"]
contract={"calls":[{"name":"inspect_image","arguments":{"path":"data/boat1.jpg"}}],"answer_from_tools":[{"name":"inspect_image","fields":["width","height"]}]}
vt=Agent(llm,R,"plan_verify",completion_contract=contract).run(q,"voice_conversation",max_steps=14)
answer=vt["final"];response=answer if isinstance(answer,str) else json.dumps(answer)
reply=R.call("text_to_speech",{"text":response,"output":"results/audio/agent_reply.wav"})
rt=R.call("speech_to_text",{"path":"results/audio/agent_reply.wav"})
dump(ROOT/"results/voice_demo.json",{"synthetic_input":True,"reference_command":spoken,"input_tts":source,"stt":transcript,"agent_trace":"results/traces/voice_conversation.json","agent_answer":answer,"response_tts":reply,"response_stt":rt,"completion_verified":vt.get("completion_verified",False)})
phase("skill_codegen")
contract={"calls":[{"name":"skill:image-quality-audit"},{"name":"inspect_image","arguments":{"path":"data/color_scene.png"}},{"name":"generate_code"}],"generated_outputs":["mask.png","overlay.png"]}
q="Use the appropriate Skill to analyze data/color_scene.png. Read the Skill, inspect the input, and determine whether the eleven tools can produce a red-region binary mask AND a marked centroid overlay. If code is missing, write it yourself with generate_code. Generated code must read /input/color_scene.png, save /output/mask.png and /output/overlay.png, and print JSON with red_pixels and centroid. Report actual measured results. Call load_image_quality_skill to read that Skill."
Agent(llm,R,"plan_verify",skills=True,completion_contract=contract).run(q,"skill_codegen",max_steps=18)
llm.close()
phase("verification")
verification=subprocess.run([sys.executable,str(ROOT/"scripts/verify_results.py")],cwd=ROOT)
subprocess.run([sys.executable,str(ROOT/"scripts/build_report.py")],cwd=ROOT,check=True)
state_path=ROOT.parent/"progress.json";state=json.loads(state_path.read_text())
state["status"]="recovery verified; final report review and GitHub upload pending" if verification.returncode==0 else "multimodal recovery finished; verification needs review"
state["verification_exit"]=verification.returncode
dump(state_path,state)
print("RECOVERY_COMPLETE",verification.returncode,flush=True)
