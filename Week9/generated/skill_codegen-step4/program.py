import cv2
import numpy as np

# Read the image
image = cv2.imread('/input/color_scene.png')

# Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define HSV range for red
lower_red = np.array([0, 100, 100])
upper_red = np.array([10, 255, 255])
red_mask = cv2.inRange(hsv, lower_red, upper_red)

# Calculate centroid of red region
red_pixels = np.where(red_mask == 255)
if len(red_pixels[0]) == 0:
    centroid = (0, 0)
else:
    centroid = (np.mean(red_pixels[0]), np.mean(red_pixels[1]))

# Save the mask and overlay
cv2.imwrite('/output/mask.png', red_mask)
overlay = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
overlay[red_mask == 255] = [0, 0, 255]
cv2.imwrite('/output/overlay.png', overlay)

# Print JSON with results
print({"red_pixels": len(red_pixels[0]), "centroid": centroid})