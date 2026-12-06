---
name: panorama-workflow
description: Build and validate a panorama from two overlapping photographs using the image tools. Use when the user requests stitching or a panorama.
---
# Panorama workflow
Use acquire_photo if the requested benchmark images are absent. Inspect dimensions and estimate feature matches before stitching. Use stitch_images with the actual returned paths; inspect its inlier count and reprojection error before reporting success. Fewer than eight inliers is a failure. Retain sources and output paths. Report overlap, dimensions, and the limits of a planar homography (parallax and moving objects can cause ghosts).
The existing match_features and stitch_images functions implement this workflow. Do not generate replacement code when these tools can do the requested job.
