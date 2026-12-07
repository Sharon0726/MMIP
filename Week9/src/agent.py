"""Open-source local ReAct agent: model selects one action per observation."""
import json, time, re, os, hashlib
from pathlib import Path
from common import ROOT, dump, digest
STYLES={
 "zero_shot":"Select the next useful action from the tool menu using the observed results.",
 "few_shot":'Worked example 1 (different order from the evaluated tasks):\nUser: Buy one pen delivered to Taipei with code NONE.\nAssistant: {"action":"lookup_product","arguments":{"sku":"pen"}}\nObservation: {"sku":"pen","unit_price":30,"currency":"TWD"}\nAssistant: {"action":"calculate_subtotal","arguments":{"items":[{"sku":"pen","quantity":1}]}}\nObservation: {"subtotal":30,"currency":"TWD"}\nAssistant: {"action":"apply_discount","arguments":{"subtotal":30,"code":"NONE"}}\nObservation: {"discounted_subtotal":30,"discount":0,"code":"NONE"}\nAssistant: {"action":"quote_shipping","arguments":{"discounted_subtotal":30,"city":"Taipei"}}\nObservation: {"shipping":60,"total":90,"currency":"TWD"}\nAssistant: {"action":"final","answer":{"subtotal":30,"discounted_subtotal":30,"shipping":60,"total":90}}\nWorked example 2:\nUser: Can I buy six SSDs?\nAssistant: {"action":"check_inventory","arguments":{"sku":"ssd","quantity":6}}\nObservation: {"sku":"ssd","requested":6,"stock":5,"available_quantity":5,"fulfilled":false}\nAssistant: {"action":"final","answer":{"available_quantity":5,"fulfilled":false}}\nExamples end. Now solve the actual user request using its quantities, code and city.',
 "plan_verify":"Before acting, identify missing facts in a single short decision summary. Execute the necessary tools, then verify the final answer against observations, including units, stock limits and discounts. Never invent tool outputs."
}
class LocalLLM:
 def __init__(self,model_id):
  import torch
  from transformers import AutoTokenizer, AutoModelForCausalLM
  self.device="cpu" if os.environ.get("MMIP_DEVICE")=="cpu" else "cuda:0"
  torch.set_num_threads(8 if self.device=="cpu" else 4)
  if self.device=="cpu":
   if os.environ.get("CUDA_VISIBLE_DEVICES")!="":raise RuntimeError("CPU mode requires CUDA_VISIBLE_DEVICES empty")
  else:
   if not os.environ.get("MMIP_GPU_UUID"):raise RuntimeError("Run GPU mode via scripts/gpu_guard.py")
   if torch.cuda.device_count()!=1:raise RuntimeError("Exactly one visible usable GPU is required")
  self.dtype=torch.float32 if self.device=="cpu" else torch.float16
  self.id=model_id;self.torch=torch
  self.tokenizer=AutoTokenizer.from_pretrained(model_id,local_files_only=True)
  self.model=AutoModelForCausalLM.from_pretrained(model_id,torch_dtype=self.dtype,local_files_only=True,attn_implementation="sdpa").to(self.device).eval()
  self.revision=getattr(self.model.config,"_commit_hash",None)
  self.calls=0
 def generate(self,messages,max_new_tokens=600):
  encoded=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt",return_dict=True,enable_thinking=False).to(self.device)
  start=time.perf_counter()
  with self.torch.inference_mode():
   tokens=self.model.generate(**encoded,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=self.tokenizer.eos_token_id)
  if self.device!="cpu":self.torch.cuda.synchronize()
  self.calls+=1
  raw=self.tokenizer.decode(tokens[0][encoded["input_ids"].shape[-1]:],skip_special_tokens=True)
  raw=re.sub(r"<think>.*?</think>","",raw,flags=re.S).strip()
  return raw,{"seconds":time.perf_counter()-start,"input_tokens":encoded["input_ids"].shape[-1],"output_tokens":tokens.shape[-1]-encoded["input_ids"].shape[-1]}
 def close(self):
  del self.model
  if self.device!="cpu":self.torch.cuda.empty_cache()
def parse_action(raw):
 raw=re.sub(r"^\x60\x60\x60(?:json)?\s*|\x60\x60\x60$","",raw.strip()).strip()
 start=raw.find("{")
 if start<0:raise ValueError("No JSON object")
 obj,end=json.JSONDecoder().raw_decode(raw[start:])
 if not isinstance(obj,dict) or "action" not in obj:raise ValueError("Missing action")
 return obj
class Agent:
 def __init__(self,llm,registry,style="zero_shot",skills=False,completion_contract=None):
  self.llm=llm;self.registry=registry;self.style=style;self.skills=skills;self.completion_contract=completion_contract
 def menu(self):
  menu=self.registry.menu()
  if self.skills:
   for name,desc in [("panorama-workflow","Read instructions for a panorama task."),("image-quality-audit","Read instructions for image quality or red mask and centroid tasks.")]:
    menu.append({"name":"skill:"+name,"description":desc,"parameters":{"type":"object","properties":{},"additionalProperties":False}})
   menu.append({"name":"generate_code","description":"Write missing image processing code after reading a relevant Skill. Python cv2/numpy/json only. Read /input/, write /output/.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"],"additionalProperties":False}})
  return menu
 def run(self,question,run_id,max_steps=12):
  menu=self.menu()
  system='You are a local ReAct agent. Return exactly one JSON object per turn. For a tool: {"reason":"short decision summary","action":"tool_name","arguments":{...}}. To finish: {"action":"final","answer":{...}}. Do not emit private chain-of-thought, markdown or simulated observations. Use only actual tool observations. Tools run after your response. A final answer is not a tool. Available tools: '+json.dumps(menu,ensure_ascii=False)+"\n"+STYLES[self.style]
  if self.skills:system+=" Read an appropriate Skill before a multi-step image workflow. Every decision has access to all 2 Skills, 11 Functions, and generate_code."
  if self.completion_contract:
   system+=" Completion requires actual observed execution, not a plausible answer. The validator will reject premature final responses. Requirements: "+json.dumps(self.completion_contract)+" Action must be an exact menu name, e.g. inspect_image or skill:image-quality-audit; never use the generic names tool or skill."
  messages=[{"role":"system","content":system},{"role":"user","content":question}]
  trace={"run_id":run_id,"model":self.llm.id,"revision":self.llm.revision,"device":self.llm.device,"dtype":str(self.llm.dtype),"style":self.style,"question":question,"menu":menu,"system_prompt":system,"steps":[],"final":None,"status":"running","completion_contract":self.completion_contract}
  start=time.perf_counter();loaded=set()
  for step in range(max_steps):
   raw,timing=self.llm.generate(messages,1500 if self.skills else 600)
   entry={"step":step+1,"available_actions":[m["name"] for m in menu],"raw_response":raw,**timing}
   messages.append({"role":"assistant","content":raw})
   try:
    action=parse_action(raw);entry["decision"]=action
    name=action["action"];args=action.get("arguments",{})
    if self.completion_contract and name=="skill" and action.get("name") in {m["name"] for m in menu}:
     entry["protocol_normalization"]={"from":name,"to":action["name"]};name=action["name"];action["action"]=name
    if name=="final":
     if self.completion_contract:
      from completion import check_completion
      issues=check_completion(trace,action.get("answer"),self.completion_contract)
      if issues:raise ValueError("Completion not verified: "+"; ".join(issues))
      trace["completion_verified"]=True
     trace["final"]=action.get("answer");trace["status"]="finished";trace["steps"].append(entry);break
    if self.completion_contract and name not in {m["name"] for m in menu}:
     raise ValueError("Unknown action "+str(name)+". Use an exact name: "+", ".join(m["name"] for m in menu))
    if name.startswith("skill:") and self.skills:
     skill=name.split(":",1)[1]
     if skill not in {"panorama-workflow","image-quality-audit"}:raise ValueError("Unknown skill")
     observation={"skill":skill,"content":(ROOT/"skills"/skill/"SKILL.md").read_text()}
     loaded.add(skill)
    elif name=="generate_code" and self.skills:
     if not loaded:raise ValueError("Read a relevant Skill first")
     from sandbox import run_generated
     observation=run_generated(args["code"],run_id+"-step"+str(step+1))
    else:observation=self.registry.call(name,args)
    entry["observation"]=observation
   except Exception as e:
    observation={"error":type(e).__name__+": "+str(e)}
    entry["observation"]=observation
   messages.append({"role":"user","content":"Actual tool observation: "+json.dumps(observation,ensure_ascii=False)})
   trace["steps"].append(entry)
   dump(ROOT/"results/traces"/(run_id+".json"),trace)
  if trace["status"]=="running":trace["status"]="max_steps"
  trace["seconds"]=time.perf_counter()-start
  trace["llm_calls"]=len(trace["steps"])
  dump(ROOT/"results/traces"/(run_id+".json"),trace)
  return trace
class ResponseCache:
 """Exact request cache. Includes code, model, prompt, input bytes; validates output bytes."""
 def __init__(self):self.directory=ROOT.parent/"work/response_cache";self.directory.mkdir(exist_ok=True)
 def key(self,agent,question,inputs):
  source_hash={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/"src").glob("*.py"))}
  payload={"model":agent.llm.id,"revision":agent.llm.revision,"device":agent.llm.device,"dtype":str(agent.llm.dtype),"style":agent.style,"skills":agent.skills,"completion_contract":agent.completion_contract,"controller":type(agent).__name__,"question":question,"menu":agent.menu(),"sources":source_hash,"inputs":{p:digest(ROOT/p) for p in inputs}}
  return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
 def execute(self,agent,question,run_id,inputs):
  start=time.perf_counter();key=self.key(agent,question,inputs);p=self.directory/(key+".json")
  if p.exists():
   saved=json.loads(p.read_text())
   if all((ROOT/name).is_file() and digest(ROOT/name)==sha for name,sha in saved["artifacts"].items()):
    return {"cache_hit":True,"seconds":time.perf_counter()-start,"llm_calls":0,"trace":saved["trace"],"key":key}
  trace=agent.run(question,run_id)
  artifacts={}
  for step in trace["steps"]:
   obs=step.get("observation",{})
   path=obs.get("path")
   if path and (ROOT/path).is_file():artifacts[path]=digest(ROOT/path)
  if trace["status"]=="finished" and (trace.get("completion_verified") or not any("error" in s.get("observation",{}) for s in trace["steps"])):
   dump(p,{"trace":trace,"artifacts":artifacts})
  return {"cache_hit":False,"seconds":time.perf_counter()-start,"llm_calls":trace["llm_calls"],"trace":trace,"key":key}
