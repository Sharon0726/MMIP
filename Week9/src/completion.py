"""Check observable completion without choosing actions for the language model."""
import json
from pathlib import Path
from common import ROOT
def successful_steps(trace):
 return [s for s in trace["steps"] if s.get("observation") is not None and "error" not in s["observation"] and s["observation"].get("returncode",0)==0]
def check_completion(trace,answer,contract):
 good=successful_steps(trace);issues=[]
 for rule in contract.get("calls",[]):
  matches=[s for s in good if s.get("decision",{}).get("action")==rule["name"] and all(s["decision"].get("arguments",{}).get(k)==v for k,v in rule.get("arguments",{}).items())]
  if len(matches)<rule.get("min_count",1):issues.append("Need observed execution of "+rule["name"]+" "+json.dumps(rule.get("arguments",{})))
 for name in contract.get("files",[]):
  p=(ROOT/name).resolve()
  if not p.is_relative_to(ROOT) or not p.is_file() or p.stat().st_size==0:issues.append("Missing output file "+name)
 rendered=json.dumps(answer,ensure_ascii=False)
 for text in contract.get("answer_includes",[]):
  if str(text) not in rendered:issues.append("Final answer must include actual output "+str(text))
 for rule in contract.get("answer_from_tools",[]):
  rows=[s["observation"] for s in good if s.get("decision",{}).get("action")==rule["name"]]
  if rows:
   for key in rule["fields"]:
    if key not in rows[-1] or str(rows[-1][key]) not in rendered:issues.append("Final "+key+" must match observed "+str(rows[-1].get(key)))
 if contract.get("generated_outputs"):
  generations=[s["observation"] for s in good if s.get("decision",{}).get("action")=="generate_code"]
  if not generations:issues.append("No generated program executed successfully")
  else:
   obs=generations[-1];folder=(ROOT/obs["program"]).parent
   for name in contract["generated_outputs"]:
    p=folder/name
    if not p.is_file() or p.stat().st_size==0:issues.append("Generated program did not save "+name)
   try:
    stdout=obs["stdout"];metrics=json.JSONDecoder().raw_decode(stdout[stdout.index("{"):])[0]
    if "red_pixels" not in metrics or "centroid" not in metrics:issues.append("Generated JSON must contain red_pixels and centroid")
    if contract.get("validate_mask_centroid"):
     import cv2,numpy as np
     mask=cv2.imread(str(folder/"mask.png"),0);overlay=cv2.imread(str(folder/"overlay.png"))
     if mask is None or overlay is None:issues.append("Mask and overlay must be readable images")
     else:
      yy,xx=np.where(mask>0)
      if not len(xx):issues.append("Mask unexpectedly empty for the requested color scene")
      else:
       xy=[float(xx.mean()),float(yy.mean())]
       if metrics.get("red_pixels")!=len(xx):issues.append("Pixel count mismatch: your JSON reports "+str(metrics.get("red_pixels"))+" but the saved mask contains "+str(len(xx))+" nonzero pixels. A binary uint8 mask has values 0 and 255, so summing its values overcounts by 255. Repair the program to count nonzero mask pixels dynamically, cast to Python int, and execute again; do not hardcode the measured count.")
       centroid=np.asarray(metrics.get("centroid",[]))
       if centroid.shape!=(2,) or not np.allclose(centroid,xy,atol=0.01):issues.append("Centroid mismatch: report floating-point [x,y] derived from nonzero mask coordinates; current JSON="+str(metrics.get("centroid"))+", measured="+str(xy))
       if overlay.shape[:2]!=mask.shape:issues.append("Overlay dimensions differ from input mask")
       else:
        dominant=np.median(overlay[mask>0].astype(float),axis=0)
        contrast=np.linalg.norm(overlay.astype(float)-dominant,axis=2)>50
        cx,cy=round(xy[0]),round(xy[1]);patch=contrast[max(0,cy-8):cy+9,max(0,cx-8):cx+9]
        if not patch.any() or float(contrast[mask>0].mean())>=0.15:issues.append("Overlay must contain a localized visible contrasting centroid marker; a recolored mask alone is insufficient")
   except (ValueError,KeyError,TypeError):issues.append("Repair generated Python to print valid JSON with json.dumps, native numeric values, red_pixels and centroid")
 return issues
