import mmap
import os
import struct
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort

MODEL_PATH = Path("/model/resnet18.onnx")
COUNTER_DIRECTORY = Path("/dev/shm/model-executions")
COUNTERS = struct.Struct("=8Q")
SLOT = struct.Struct("=Q")


class ResNet18:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("BENCH_ORT_THREADS", "1"))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.lock = Lock()
        COUNTER_DIRECTORY.mkdir(exist_ok=True)
        with (COUNTER_DIRECTORY / f"{os.getpid()}.counts").open("x+b") as stream:
            stream.truncate(COUNTERS.size)
            self.executions = mmap.mmap(stream.fileno(), COUNTERS.size)
        print(
            f"Loaded {MODEL_PATH.name} with ORT {ort.__version__} (CPUExecutionProvider), "
            f"pid={os.getpid()}, intra_op={options.intra_op_num_threads}",
            flush=True,
        )

    def predict(self, value, max_batch_size=1):
        tensor = np.asarray(value, dtype=np.float32, order="C")
        if tensor.shape[1:] != (3, 224, 224) or not 1 <= len(tensor) <= max_batch_size:
            raise ValueError(f"input must have shape [N, 3, 224, 224] with 1 <= N <= {max_batch_size}")
        if not np.isfinite(tensor).all():
            raise ValueError("input must contain only finite values")
        with self.lock:
            logits = self.session.run(["logits"], {"input": tensor})[0]
            offset = (len(tensor) - 1) * SLOT.size
            count, = SLOT.unpack_from(self.executions, offset)
            SLOT.pack_into(self.executions, offset, count + 1)
            return logits

    def execution_counts(self):
        totals = [0] * 8
        for file in COUNTER_DIRECTORY.glob("*.counts"):
            snapshot = file.read_bytes()
            if len(snapshot) == COUNTERS.size:
                for index, count in enumerate(COUNTERS.unpack(snapshot)):
                    totals[index] += count
        return {size: count for size, count in enumerate(totals, 1) if count}
