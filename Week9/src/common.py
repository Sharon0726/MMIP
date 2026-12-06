import json, hashlib, inspect, time
from pathlib import Path
import jsonschema
ROOT=Path(__file__).resolve().parents[1]
def dump(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def safe_path(path):
 p=(ROOT/path).resolve()
 if not p.is_relative_to(ROOT):raise ValueError("Path must remain inside Week9")
 return p
class Registry:
 def __init__(self):self.tools={};self.schemas={}
 def tool(self,fn):
  props={};required=[]
  for name,p in inspect.signature(fn).parameters.items():
   typ={str:"string",int:"integer",float:"number",list:"array",dict:"object",bool:"boolean"}.get(p.annotation,"string")
   props[name]={"type":typ}
   if p.default is inspect.Parameter.empty:required.append(name)
   else:props[name]["default"]=p.default
  self.tools[fn.__name__]=fn
  self.schemas[fn.__name__]={"name":fn.__name__,"description":inspect.getdoc(fn),"parameters":{"type":"object","properties":props,"required":required,"additionalProperties":False}}
  return fn
 def call(self,name,args):
  if name not in self.tools:raise ValueError("Unknown tool: "+name)
  try:jsonschema.validate(args,self.schemas[name]["parameters"])
  except jsonschema.ValidationError as e:raise ValueError("Invalid arguments: "+e.message) from e
  return self.tools[name](**args)
 def menu(self):return list(self.schemas.values())
