import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump
from text_tools import R as T
from image_tools import R as I
import cv2,numpy as np
text_calls=[("lookup_product",{"sku":"notebook"}),("check_inventory",{"sku":"keyboard","quantity":4}),("calculate_subtotal",{"items":[{"sku":"notebook","quantity":3},{"sku":"pen","quantity":2}]}),("apply_discount",{"subtotal":420,"code":"STUDENT10"}),("quote_shipping",{"discounted_subtotal":378,"city":"Hsinchu"})]
records=[]
for name,args in text_calls:records.append({"function":name,"arguments":args,"returned":T.call(name,args)})
dump(ROOT/"results/text_function_calls.json",records)
calls=[
 ("acquire_photo",{"name":"boat1.jpg","output":"data/boat1.jpg"}),
 ("acquire_photo",{"name":"boat2.jpg","output":"data/boat2.jpg"}),
 ("inspect_image",{"path":"data/boat1.jpg"}),
 ("resize_image",{"path":"data/boat1.jpg","width":640,"output":"results/images/boat_small.png"}),
 ("crop_image",{"path":"data/boat1.jpg","x":100,"y":100,"width":300,"height":200,"output":"results/images/boat_crop.png"}),
 ("grayscale_image",{"path":"data/boat1.jpg","output":"results/images/boat_gray.png"}),
 ("edge_image",{"path":"data/boat1.jpg","output":"results/images/boat_edges.png"}),
 ("color_histogram",{"path":"data/boat1.jpg","bins":8}),
 ("match_features",{"left":"data/boat1.jpg","right":"data/boat2.jpg"}),
 ("stitch_images",{"left":"data/boat1.jpg","right":"data/boat2.jpg","output":"results/images/panorama.png"})
]
records=[]
for name,args in calls:
 start=time.perf_counter();result=I.call(name,args)
 records.append({"function":name,"arguments":args,"returned":result,"seconds":time.perf_counter()-start})
 print(name,json.dumps(result),flush=True)
dump(ROOT/"results/image_function_calls.json",records)
# Known reference for generated-code validation: 100 x 80 pure red rectangle.
scene=np.full((240,320,3),220,np.uint8)
scene[60:140,40:140]=(0,0,255)
scene[140:200,200:280]=(255,0,0)
scene[20:50,200:250]=(0,255,0)
cv2.imwrite(str(ROOT/"data/color_scene.png"),scene)
mask=np.zeros((240,320),np.uint8);mask[60:140,40:140]=255
# Keep ground truth OUTSIDE the generated-code sandbox's visible inputs.
cv2.imwrite(str(ROOT/"results/images/red_mask_reference.png"),mask)
dump(ROOT/"results/segmentation_reference.json",{"red_pixels":8000,"centroid":[89.5,99.5],"fraction":8000/(240*320)})
print("CPU evidence ready",flush=True)
