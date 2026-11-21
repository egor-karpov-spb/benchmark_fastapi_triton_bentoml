TRITON_MODEL = "/v2/models/resnet18"
CONFIGURATIONS = {
    "fastapi_no_batch": ("fastapi", "fastapi", 1),
    "triton_no_batch": ("triton", "triton", 1),
    "bentoml_no_batch": ("bentoml", "bentoml", 1),
    "triton_batch": ("triton-batch", "triton", 4),
    "bentoml_batch": ("bentoml-batch", "bentoml", 4),
}
