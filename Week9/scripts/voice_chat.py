"""One WAV conversation turn on 91; repeat with the same history for dialogue."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump,safe_path
from agent import LocalLLM
from native_agent import NativeAgent as Agent
from image_tools import R
p=argparse.ArgumentParser()
p.add_argument("--audio",required=True,help="WAV path relative to Week9")
p.add_argument("--history",default="results/conversation_history.json")
p.add_argument("--model",default="Qwen/Qwen3-4B")
a=p.parse_args()
history_path=safe_path(a.history)
history=json.loads(history_path.read_text()) if history_path.exists() else []
transcript=R.call("speech_to_text",{"path":a.audio})
llm=LocalLLM(a.model)
question="Continue the conversation. Available image files are data/boat1.jpg, data/boat2.jpg and data/color_scene.png. Answer in English. Prior turns: "+json.dumps(history[-4:])+"\nCurrent spoken request: "+transcript["text"]
rid="voice_turn_"+str(len(history)+1)
trace=Agent(llm,R,"plan_verify").run(question,rid)
llm.close()
answer=trace["final"]
speech=answer.get("message",answer.get("summary",json.dumps(answer))) if isinstance(answer,dict) else str(answer)
reply=R.call("text_to_speech",{"text":str(speech)[:1500],"output":"results/audio/"+rid+"_reply.wav"})
history.append({"user":transcript["text"],"assistant":answer,"reply":reply["path"],"trace":"results/traces/"+rid+".json"})
dump(history_path,history)
print(json.dumps(history[-1],ensure_ascii=False,indent=2))
