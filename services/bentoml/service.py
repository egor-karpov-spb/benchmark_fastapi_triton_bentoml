import os
from typing import Annotated

import bentoml
import numpy as np
from bentoml.exceptions import InvalidArgument
from bentoml.validators import DType, Shape

from common.ort_model import ResNet18

ImageTensor = Annotated[np.ndarray, Shape((1, 3, 224, 224)), DType("float32")]
MAX_BATCH_SIZE = int(os.environ.get("BENCH_BENTO_MAX_BATCH_SIZE", "1"))
MAX_LATENCY_MS = int(os.environ.get("BENCH_BENTO_MAX_LATENCY_MS", "180"))
WORKERS = int(os.environ.get("BENCH_BENTO_WORKERS", "1"))
BATCH_OPTIONS = (
    {"batchable": True, "batch_dim": (0, 0), "max_batch_size": MAX_BATCH_SIZE, "max_latency_ms": MAX_LATENCY_MS}
    if MAX_BATCH_SIZE > 1
    else {"batchable": False}
)


@bentoml.service(workers=WORKERS, logging={"access": {"enabled": False}})
class InferenceService:
    def __init__(self):
        self.model = ResNet18()

    @bentoml.api(**BATCH_OPTIONS)
    def infer(self, input: ImageTensor) -> np.ndarray:
        try:
            return self.model.predict(input, max_batch_size=MAX_BATCH_SIZE)
        except ValueError as error:
            raise InvalidArgument(str(error)) from error

    @bentoml.api
    def execution_counts(self) -> dict[int, int]:
        return self.model.execution_counts()
