"""Download pinned public weights on the authorized server; never initialize CUDA."""
import os, json
from pathlib import Path
os.environ["HF_HUB_DISABLE_XET"]="1"
from huggingface_hub import snapshot_download, hf_hub_download
root=Path(__file__).resolve().parents[1]
models=["Qwen/Qwen2.5-3B-Instruct","Qwen/Qwen3-4B"]
manifest={}
pinned={"Qwen/Qwen2.5-3B-Instruct":"aa8e72537993ba99e69dfaafa59ed015b17504d1","Qwen/Qwen3-4B":"1cfa9a7208912126459214e8b04321603b3df60c"}
for repo in models:
 print("Downloading",repo,flush=True)
 path=snapshot_download(repo,revision=pinned[repo],allow_patterns=["*.json","*.safetensors","*.txt","*.model"],max_workers=2)
 manifest[repo]={"snapshot":Path(path).name}
 print("Ready",repo,flush=True)
(root/"results/model_revisions.json").write_text(json.dumps(manifest,indent=2))
voice=root.parent/"models/piper"
voice.mkdir(parents=True,exist_ok=True)
for name in ["en_US-lessac-medium.onnx","en_US-lessac-medium.onnx.json"]:
 hf_hub_download("rhasspy/piper-voices",filename="en/en_US/lessac/medium/"+name,local_dir=str(voice))
print("Models ready",flush=True)
