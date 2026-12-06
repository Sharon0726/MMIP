"""Eight image tools + online acquisition + TTS + STT = eleven tools."""
import hashlib, json, wave
from pathlib import Path
import cv2, numpy as np, requests
from common import Registry, ROOT, safe_path, digest
R=Registry()
cv2.setNumThreads(4)
def read(path):
 p=safe_path(path);im=cv2.imread(str(p))
 if im is None:raise ValueError("Cannot decode image: "+str(path))
 return im
def write(im,output):
 p=safe_path(output);p.parent.mkdir(parents=True,exist_ok=True)
 if not cv2.imwrite(str(p),im):raise ValueError("Image write failed")
 return {"path":str(p.relative_to(ROOT)),"width":int(im.shape[1]),"height":int(im.shape[0]),"sha256":digest(p)}
@R.tool
def inspect_image(path:str):
 """Return image size, brightness and Laplacian sharpness without altering it."""
 im=read(path);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 return {"path":path,"width":im.shape[1],"height":im.shape[0],"brightness":round(float(gray.mean()),3),"sharpness":round(float(cv2.Laplacian(gray,cv2.CV_64F).var()),3),"sha256":digest(safe_path(path))}
@R.tool
def resize_image(path:str,width:int,output:str):
 """Resize to requested width, preserving aspect ratio."""
 if not 16<=width<=4000:raise ValueError("width outside 16..4000")
 im=read(path);return write(cv2.resize(im,(width,round(im.shape[0]*width/im.shape[1])),interpolation=cv2.INTER_AREA),output)
@R.tool
def crop_image(path:str,x:int,y:int,width:int,height:int,output:str):
 """Crop an in-bounds rectangle using pixel coordinates."""
 im=read(path)
 if x<0 or y<0 or width<=0 or height<=0 or x+width>im.shape[1] or y+height>im.shape[0]:raise ValueError("crop out of bounds")
 return write(im[y:y+height,x:x+width],output)
@R.tool
def grayscale_image(path:str,output:str):
 """Convert BGR image to one-channel grayscale."""
 return write(cv2.cvtColor(read(path),cv2.COLOR_BGR2GRAY),output)
@R.tool
def edge_image(path:str,output:str,low:int=80,high:int=160):
 """Compute a Canny edge map and report the edge pixel ratio."""
 if not 0<=low<high<=255:raise ValueError("invalid thresholds")
 edges=cv2.Canny(read(path),low,high)
 return {**write(edges,output),"edge_ratio":round(float(np.mean(edges>0)),6)}
@R.tool
def color_histogram(path:str,bins:int=8):
 """Return normalized B,G,R channel histograms; does not segment colors."""
 if not 2<=bins<=64:raise ValueError("bins outside range")
 im=read(path)
 return {"path":path,"bins":bins,"bgr":[(cv2.calcHist([im],[c],None,[bins],[0,256]).ravel()/im.shape[0]/im.shape[1]).round(6).tolist() for c in range(3)]}
def features(a,b):
 sift=cv2.SIFT_create(nfeatures=2500)
 ka,da=sift.detectAndCompute(a,None);kb,db=sift.detectAndCompute(b,None)
 if da is None or db is None:raise ValueError("No image descriptors")
 pairs=cv2.BFMatcher().knnMatch(da,db,k=2)
 good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<0.72*n.distance]
 if len(good)<8:raise ValueError("Insufficient overlapping features")
 pa=np.float32([ka[m.queryIdx].pt for m in good]);pb=np.float32([kb[m.trainIdx].pt for m in good])
 H,mask=cv2.findHomography(pb,pa,cv2.RANSAC,3.0)
 if H is None or int(mask.sum())<8:raise ValueError("No robust homography")
 err=np.linalg.norm(cv2.perspectiveTransform(pb.reshape(-1,1,2),H).reshape(-1,2)-pa,axis=1)
 return H,{"matches":len(good),"inliers":int(mask.sum()),"inlier_ratio":round(float(mask.mean()),5),"median_reprojection_error_px":round(float(np.median(err[mask.ravel()>0])),4)}
@R.tool
def match_features(left:str,right:str):
 """Estimate SIFT feature matches and RANSAC homography between two photographs."""
 H,stats=features(read(left),read(right))
 return {**stats,"homography_right_to_left":H.tolist()}
@R.tool
def stitch_images(left:str,right:str,output:str):
 """Stitch two overlapping photographs with SIFT/RANSAC, perspective warp and distance feathering."""
 a,b=read(left),read(right);H,stats=features(a,b)
 ha,wa=a.shape[:2];hb,wb=b.shape[:2]
 corners=np.float32([[0,0],[wb,0],[wb,hb],[0,hb]]).reshape(-1,1,2)
 cb=cv2.perspectiveTransform(corners,H).reshape(-1,2)
 allc=np.vstack([cb,[[0,0],[wa,0],[wa,ha],[0,ha]]])
 lo=np.floor(allc.min(0)).astype(int);hi=np.ceil(allc.max(0)).astype(int)
 w,h=(hi-lo).tolist()
 if not 1<=w<=8000 or not 1<=h<=8000 or w*h>20000000:raise ValueError("Unstable homography canvas")
 T=np.array([[1,0,-lo[0]],[0,1,-lo[1]],[0,0,1]],dtype=float)
 A=cv2.warpPerspective(a,T,(w,h));B=cv2.warpPerspective(b,T@H,(w,h))
 ma=cv2.warpPerspective(np.ones((ha,wa),np.uint8),T,(w,h),flags=cv2.INTER_NEAREST)
 mb=cv2.warpPerspective(np.ones((hb,wb),np.uint8),T@H,(w,h),flags=cv2.INTER_NEAREST)
 da=cv2.distanceTransform(ma,cv2.DIST_L2,3);db=cv2.distanceTransform(mb,cv2.DIST_L2,3)
 weight=da/(da+db+1e-8)
 out=np.clip(A.astype(float)*weight[:,:,None]+B.astype(float)*(1-weight[:,:,None]),0,255).astype(np.uint8)
 return {**write(out,output),**stats,"overlap_pixels":int(np.sum((ma>0)&(mb>0))),"method":"SIFT + RANSAC + perspective warp + feather blend"}
@R.tool
def acquire_photo(name:str,output:str):
 """Download an actual OpenCV test photograph; name is boat1.jpg or boat2.jpg."""
 if name not in ["boat1.jpg","boat2.jpg"]:raise ValueError("Only licensed benchmark photo names are allowed")
 url="https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/"+name
 r=requests.get(url,timeout=60);r.raise_for_status()
 if len(r.content)>10000000:raise ValueError("Oversized photo")
 im=cv2.imdecode(np.frombuffer(r.content,np.uint8),cv2.IMREAD_COLOR)
 if im is None:raise ValueError("Invalid downloaded image")
 # Preserve the original downloaded bytes for provenance.
 p=safe_path(output);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(r.content)
 return {"path":output,"source":url,"sha256":digest(p),"width":im.shape[1],"height":im.shape[0]}
_voice=None
@R.tool
def text_to_speech(text:str,output:str):
 """Synthesize English speech using local Piper CPU; output must be a WAV path."""
 global _voice
 if not 1<=len(text)<=1500:raise ValueError("speech length outside range")
 if _voice is None:
  from piper import PiperVoice
  _voice=PiperVoice.load(str(ROOT.parent/"models/piper/en/en_US/lessac/medium/en_US-lessac-medium.onnx"),use_cuda=False)
 p=safe_path(output);p.parent.mkdir(parents=True,exist_ok=True)
 with wave.open(str(p),"wb") as wav:_voice.synthesize_wav(text,wav)
 with wave.open(str(p),"rb") as wav:duration=wav.getnframes()/wav.getframerate()
 return {"path":output,"text":text,"seconds":round(duration,3),"engine":"Piper en_US-lessac-medium CPU","sha256":digest(p)}
_whisper=None
@R.tool
def speech_to_text(path:str):
 """Transcribe an English WAV with local faster-whisper base.en on CPU."""
 global _whisper
 if _whisper is None:
  from faster_whisper import WhisperModel
  _whisper=WhisperModel("base.en",device="cpu",compute_type="int8",cpu_threads=4)
 segments,info=_whisper.transcribe(str(safe_path(path)),beam_size=5,language="en",vad_filter=False)
 return {"text":" ".join(s.text.strip() for s in segments),"language":info.language,"engine":"faster-whisper base.en CPU"}
