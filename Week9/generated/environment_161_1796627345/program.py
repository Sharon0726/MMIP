import cv2,json
im=cv2.imread("/input/color_scene.png")
cv2.imwrite("/output/input_copy.png",im)
print(json.dumps({"width":int(im.shape[1]),"height":int(im.shape[0])}))