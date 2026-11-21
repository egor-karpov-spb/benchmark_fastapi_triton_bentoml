from typing import Annotated

import bentoml
import numpy as np
from bentoml.exceptions import InvalidArgument
from bentoml.validators import DType, Shape

from common.ort_model import ResNet18

ImageTensor = Annotated[np.ndarray, Shape((1, 3, 224, 224)), DType("float32")]


@bentoml.service(workers=1, logging={"access": {"enabled": False}})
class InferenceService:
    def __init__(self):
        self.model = ResNet18()

    @bentoml.api(batchable=False)
    def infer(self, input: ImageTensor) -> np.ndarray:
        try:
            return self.model.predict_one(input)
        except ValueError as error:
            raise InvalidArgument(str(error)) from error
