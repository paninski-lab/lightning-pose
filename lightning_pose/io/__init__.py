"""Reading and locating the files Lightning Pose works with.

**Submodules**:

- ``io.images`` — image file discovery (the image counterpart of ``io.videos``).
- ``io.labels`` — keypoint names and labeled-data CSV parsing.
- ``io.paths`` — resolving data, label and video-directory paths, and the names of output files
  that are not tied to a video.
- ``io.videos`` — video file discovery and validation, per-video output file names, and multiview
  video-filename parsing (view/session grouping).

Weights files are handled by :mod:`lightning_pose.models.checkpoint`, not here: finding and
loading them depends on the model.
"""
