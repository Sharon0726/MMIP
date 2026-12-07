import cv2
import numpy as np
import json

# Read the input image
image = cv2.imread('/input/color_scene.png')

# Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define HSV ranges for red
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 100, 100])
upper_red2 = np.array([180, 255, 255])

# Create red masks
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

# Combine masks
mask = mask1 + mask2

# Calculate red pixels
red_pixels = np.count_nonzero(mask)

# Calculate centroid
moments = cv2.moments(mask, True)
if moments['m00'] != 0:
    cx = moments['m10'] / moments['m00']
    cy = moments['m01'] / moments['m00']
else:
    cx = 0
    cy = 0

# Create overlay image
overlay = image.copy()

# Draw a small contrasting GREEN cross at the centroid
overlay = cv2.line(overlay, (int(cx), int(cy) - 5), (int(cx), int(cy) + 5), (0, 255, 0), 2)
overlay = cv2.line(overlay, (int(cx) - 5, int(cy)), (int(cx) + 5, int(cy)), (0, 255, 0), 2)

# Save the mask and overlay
cv2.imwrite('/output/mask.png', mask)
cv2.imwrite('/output/overlay.png', overlay)

# Print JSON measurements
print(json.dumps({
    "red_pixels": int(red_pixels),
    "centroid": [float(cx), float(cy)]
}))
