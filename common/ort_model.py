from collections import Counter
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort

MODEL_PATH = Path("/model/resnet18.onnx")


class ResNet18:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.lock = Lock()
        self.executions = Counter()
        print(f"Loaded {MODEL_PATH.name} with ORT {ort.__version__} (CPUExecutionProvider)", flush=True)

    def predict(self, value, max_batch_size=1):
        tensor = np.asarray(value, dtype=np.float32, order="C")
        if tensor.shape[1:] != (3, 224, 224) or not 1 <= len(tensor) <= max_batch_size:
            raise ValueError(f"input must have shape [N, 3, 224, 224] with 1 <= N <= {max_batch_size}")
        if not np.isfinite(tensor).all():
            raise ValueError("input must contain only finite values")
        with self.lock:
            logits = self.session.run(["logits"], {"input": tensor})[0]
            self.executions[len(tensor)] += 1
            return logits

    def execution_counts(self):
        with self.lock:
            return dict(self.executions)
