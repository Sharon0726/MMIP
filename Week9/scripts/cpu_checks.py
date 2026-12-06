import sys,json,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump,safe_path
from image_tools import R
from sandbox import run_generated
checks={}
try:safe_path("../escape");checks["path_escape_rejected"]=False
except ValueError:checks["path_escape_rejected"]=True
try:run_generated("import os\nprint(os.environ)","validation_forbidden");checks["forbidden_import_rejected"]=False
except ValueError:checks["forbidden_import_rejected"]=True
test='import cv2\nimport json\nim=cv2.imread("/input/color_scene.png")\nprint(json.dumps({"width":int(im.shape[1]),"height":int(im.shape[0])}))'
sandbox=run_generated(test,"validation_sandbox")
checks["sandbox_image_read"]=sandbox["returncode"]==0 and json.loads(sandbox["stdout"])=={"width":320,"height":240}
checks["sandbox_observation"]=sandbox
for f in ["panorama-workflow","image-quality-audit"]:
 import yaml
 path=ROOT/"skills"/f/"SKILL.md"
 fields=yaml.safe_load(path.read_text().split("---")[1])
 checks[f+"_frontmatter"]=fields.get("name")==f and bool(fields.get("description"))
speech="Please inspect the image and tell me its width and height."
tts=R.call("text_to_speech",{"text":speech,"output":"results/audio/smoke_command.wav"})
stt=R.call("speech_to_text",{"path":"results/audio/smoke_command.wav"})
checks["tts_wav_nonempty"]=tts["seconds"]>1
checks["stt_nonempty"]=len(stt["text"])>10
checks["speech_roundtrip"]={"reference":speech,"tts":tts,"stt":stt}
dump(ROOT/"results/cpu_checks.json",checks)
print(json.dumps(checks,indent=2),flush=True)
assert all(v for k,v in checks.items() if isinstance(v,bool))
