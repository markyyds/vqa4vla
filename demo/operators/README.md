# Annotation operators

`integrated_object_mapper/pipeline.py` parses the instruction, requests a VLM
point, selects the SAM3 target mask, and tracks the object.
`video_gripper_detection_mapper/pipeline.py` proposes gripper masks with SAM3,
selects a candidate with the VLM, and tracks the gripper.

`video_object_detection_mapper/` provides the shared image, tracking, and VLM
utilities. Its VLM client combines multiple images into a labeled contact sheet
for endpoints that accept one image per request.

The operators require PyTorch with CUDA, a Transformers installation providing
`Sam3Model` and `Sam3TrackerVideoModel`, ModelScope, NumPy, pandas, Polars,
PyArrow, OpenCV, imageio, and Pillow. Install them and SAM3 weights in the
environment selected by `DEMO_PYTHON`. Set `VLM_MODEL` and `VLM_URL` to your
inference service.
Operator outputs are written to `demo/output/`.
