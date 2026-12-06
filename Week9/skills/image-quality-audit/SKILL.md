---
name: image-quality-audit
description: Measure image quality or validate a requested color mask and marked centroid. Use for quantitative image audits and color-region analysis.
---
# Image quality audit
Inspect the input with inspect_image and use color_histogram for global color distribution. Brightness and Laplacian sharpness are descriptive metrics, not universal quality scores.
For a requested red-region mask plus centroid overlay, the eleven registered functions have no segmentation or centroid operator. Do not substitute a histogram or grayscale result. After checking the tools, choose generate_code to implement the missing operation with cv2 and numpy, read the actual requested image, save the mask and overlay in generated/, and print JSON measurements.
For an RGB red target, use both OpenCV HSV hue ranges near 0 and 179, sufficient saturation and value, binary moments, and explicitly handle an empty mask. Verify the generated files and measurements against the task's known synthetic reference before claiming success. No ready-made segmentation script is bundled with this skill.
