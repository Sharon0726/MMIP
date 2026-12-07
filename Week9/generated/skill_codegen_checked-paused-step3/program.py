import cv2
import numpy as np
import json

# Read the input image
image = cv2.imread('data/color_scene.png')

# Convert to HSV color space
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define HSV ranges for red color
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 100, 100])
upper_red2 = np.array([180, 255, 255])

# Create red masks
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

# Combine the masks
red_mask = cv2.bitwise_or(mask1, mask2)

# Find the centroid of the red region
contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if contours:
 centroid = cv2.moments(contours[0])
 x = int(centroid['m10'] / centroid['m00'])
 y = int(centroid['m01'] / centroid['m00'])

 # Draw a small contrasting cross or circle at the measured centroid
overlay = image.copy()
overlay = cv2.circle(overlay, (x, y), 5, (0, 0, 255), -1)

 # Save the mask and overlay
 cv2.imwrite('output/mask.png', red_mask)
 cv2.imwrite('output/overlay.png', overlay)

 # Calculate the number of red pixels
 red_pixels = np.sum(red_mask)

 # Print the JSON measurements
 print(json.dumps({"red_pixels": red_pixels, "centroid": [x, y]}))
else:
 print(json.dumps({"red_pixels": 0, "centroid": [0, 0]}))