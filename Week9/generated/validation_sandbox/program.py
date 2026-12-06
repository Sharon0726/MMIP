import cv2
import json
im=cv2.imread("/input/color_scene.png")
print(json.dumps({"width":int(im.shape[1]),"height":int(im.shape[0])}))