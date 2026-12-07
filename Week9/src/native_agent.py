"""Qwen native Hermes-style tool protocol, with independently checked completion."""
import json,re,time,copy,os,socket
from common import ROOT,dump
from agent import Agent
from completion import check_completion
ALIASES={"skill:panorama-workflow":"load_panorama_skill","skill:image-quality-audit":"load_image_quality_skill"}
class NativeAgent(Agent):
 def native_menu(self):
  result=[]
  for item in self.menu():
   item=copy.deepcopy(item);item["name"]=ALIASES.get(item["name"],item["name"])
   result.append({"type":"function","function":item})
  return result
 def generate_native(self,messages,menu,max_tokens):
  llm=self.llm
  encoded=llm.tokenizer.apply_chat_template(messages,tools=menu,tokenize=True,add_generation_prompt=True,return_tensors="pt",return_dict=True,enable_thinking=False).to(llm.device)
  start=time.perf_counter()
  with llm.torch.inference_mode():
   output=llm.model.generate(**encoded,max_new_tokens=max_tokens,do_sample=False,pad_token_id=llm.tokenizer.eos_token_id)
  if llm.device!="cpu":llm.torch.cuda.synchronize()
  llm.calls+=1
  raw=llm.tokenizer.decode(output[0][encoded["input_ids"].shape[-1]:],skip_special_tokens=True)
  raw=re.sub(r"<think>.*?</think>","",raw,flags=re.S).strip()
  return raw,{"seconds":time.perf_counter()-start,"input_tokens":encoded["input_ids"].shape[-1],"output_tokens":output.shape[-1]-encoded["input_ids"].shape[-1]}
 def run(self,question,run_id,max_steps=18):
  menu=self.native_menu();canonical_menu=self.menu();allowed={x["name"] for x in canonical_menu}
  alias_to_name={v:k for k,v in ALIASES.items()}
  contract=copy.deepcopy(self.completion_contract or {})
  for rule in contract.get("calls",[]):rule["name"]=ALIASES.get(rule["name"],rule["name"])
  system=f"You operate real Python tools on host {os.environ.get('MMIP_HOST',socket.gethostname())}. Use function calls to execute the user's request. Never invent image dimensions, match counts, files or successful actions. After each actual tool response decide the next useful action. Give a concise final answer only after the requested files and observations exist. All declared tools remain available at every decision."
  if self.skills:system+=" Read a relevant Skill before the image workflow. If that Skill reveals a missing operation, use generate_code to write and run Python; otherwise use the existing tools."
  if contract:system+=" Completion is checked against these observable requirements: "+json.dumps(contract)
  messages=[{"role":"system","content":system},{"role":"user","content":question}]
  trace={"run_id":run_id,"host":os.environ.get("MMIP_HOST",socket.gethostname()),"hostname":socket.gethostname(),"model":self.llm.id,"revision":self.llm.revision,"device":self.llm.device,"dtype":str(self.llm.dtype),"style":self.style,"protocol":"Qwen native Hermes tool calls","question":question,"menu":canonical_menu,"native_tool_menu":menu,"skill_name_mapping":ALIASES if self.skills else {},"system_prompt":system,"completion_contract":self.completion_contract,"steps":[],"model_turns":[],"status":"running","final":None}
  trace["rendered_initial_prompt"]=self.llm.tokenizer.apply_chat_template(messages,tools=menu,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  start=time.perf_counter();loaded={}
  for turn in range(max_steps):
   raw,timing=self.generate_native(messages,menu,1800 if self.skills else 650)
   trace["model_turns"].append({"turn":turn+1,"raw_response":raw,**timing})
   messages.append({"role":"assistant","content":raw})
   blocks=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",raw,flags=re.S)
   if not blocks:
    # Missing closing tag can occur at token limit: reject, never run partial code.
    if "<tool_call>" in raw:
     observation={"error":"Incomplete tool call. Return a complete JSON call within <tool_call> tags."}
     trace["steps"].append({"step":len(trace["steps"])+1,"model_turn":turn+1,"available_actions":sorted(allowed),"raw_response":raw,"observation":observation})
     messages.append({"role":"user","content":json.dumps(observation)});continue
    try:answer=json.loads(raw)
    except ValueError:answer=raw
    if isinstance(answer,dict) and answer.get("action")=="final":answer=answer.get("answer")
    issues=check_completion(trace,answer,self.completion_contract or {})
    entry={"step":len(trace["steps"])+1,"model_turn":turn+1,"available_actions":sorted(allowed),"raw_response":raw,"decision":{"action":"final","answer":answer}}
    if issues:
     entry["observation"]={"error":"Completion not verified: "+"; ".join(issues)}
     messages.append({"role":"user","content":"These requirements are still unfulfilled. Call the relevant functions now instead of repeating a final answer: "+"; ".join(issues)})
     trace["steps"].append(entry)
    else:
     trace["steps"].append(entry);trace["final"]=answer;trace["status"]="finished";trace["completion_verified"]=True;break
   else:
    for block in blocks:
     entry={"step":len(trace["steps"])+1,"model_turn":turn+1,"available_actions":sorted(allowed),"raw_response":raw}
     call_name="invalid"
     try:
      call=json.loads(block);call_name=call["name"];name=alias_to_name.get(call_name,call_name);args=call.get("arguments",{})
      if isinstance(args,str):args=json.loads(args)
      entry["decision"]={"action":name,"arguments":args}
      if name!=call_name:entry["protocol_normalization"]={"native_name":call_name,"canonical_name":name}
      if name not in allowed:raise ValueError("Unknown function "+str(call_name))
      if name.startswith("skill:") and self.skills:
       skill=name.split(":",1)[1]
       observation={"skill":skill,"content":(ROOT/"skills"/skill/"SKILL.md").read_text()}
       loaded[skill]=turn+1
      elif name=="generate_code" and self.skills:
       if not loaded or not any(t<turn+1 for t in loaded.values()):raise ValueError("Read a relevant Skill and observe its response in a prior model turn before generating code")
       from sandbox import run_generated
       observation=run_generated(args["code"],run_id+"-step"+str(entry["step"]))
      else:observation=self.registry.call(name,args)
     except Exception as e:observation={"error":type(e).__name__+": "+str(e)}
     entry["observation"]=observation;trace["steps"].append(entry)
     messages.append({"role":"tool","name":call_name,"content":json.dumps(observation,ensure_ascii=False)})
   dump(ROOT/"results/traces"/(run_id+".json"),trace)
  if trace["status"]=="running":trace["status"]="max_steps"
  trace["seconds"]=time.perf_counter()-start;trace["llm_calls"]=len(trace["model_turns"])
  dump(ROOT/"results/traces"/(run_id+".json"),trace)
  return trace
