import json

import numpy as np
import onnxruntime as ort
import torch

from preparation import CORPUS, MODEL, load_source, sha256, write_manifest

RTOL = 1e-4
ATOL = 1e-5
BATCH_SIZES = (1, 2, 4, 8)


def check_output(actual, expected):
    if actual.shape != expected.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise ValueError(f"Invalid logits with shape {actual.shape} and dtype {actual.dtype}")
    return {
        "allclose": bool(np.allclose(actual, expected, rtol=RTOL, atol=ATOL)),
        "max_abs_error": float(np.max(np.abs(actual - expected))),
        "top1_matches": int(np.sum(actual.argmax(axis=1) == expected.argmax(axis=1))),
        "sample_count": len(expected),
    }


def main():
    torch.set_num_threads(1)
    model_info = json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))
    input_path = CORPUS / "inputs.npy"
    corpus_info = json.loads(input_path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(MODEL) != model_info["sha256"] or sha256(input_path) != corpus_info["sha256"]:
        raise ValueError("Prepared model or tensors do not match their manifests")

    inputs = np.load(input_path, allow_pickle=False)
    ids = [image["id"] for image in corpus_info["images"]]
    if inputs.shape != (len(ids), 3, 224, 224) or inputs.dtype != np.float32 or not np.isfinite(inputs).all():
        raise ValueError("Invalid input corpus")
    model, weights_hash = load_source()
    if weights_hash != model_info["weights_sha256"]:
        raise ValueError("Source checkpoint differs from the checkpoint used for export")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL), sess_options=options, providers=["CPUExecutionProvider"])
    inputs_meta = [(item.name, item.type, item.shape) for item in session.get_inputs()]
    outputs_meta = [(item.name, item.type, item.shape) for item in session.get_outputs()]
    if inputs_meta != [("input", "tensor(float)", ["N", 3, 224, 224])]:
        raise ValueError(f"Unexpected ONNX input metadata: {inputs_meta}")
    if outputs_meta != [("logits", "tensor(float)", ["N", 1000])]:
        raise ValueError(f"Unexpected ONNX output metadata: {outputs_meta}")

    def infer(batch):
        return session.run(["logits"], {"input": batch})[0]

    with torch.inference_mode():
        source = np.concatenate([model(torch.from_numpy(item[None])).numpy() for item in inputs])
    if source.shape != (len(ids), 1000) or source.dtype != np.float32 or not np.isfinite(source).all():
        raise ValueError("Invalid PyTorch source logits")
    logits = np.concatenate([infer(item[None]) for item in inputs])
    source_report = check_output(logits, source)
    batch_reports = {}
    for size in (*BATCH_SIZES, 3):
        actual = np.concatenate([infer(inputs[offset : offset + size]) for offset in range(0, len(inputs), size)])
        batch_reports[str(size)] = check_output(actual, logits)

    report = {
        "onnxruntime": ort.__version__,
        "provider": session.get_providers()[0],
        "intra_op_threads": 1,
        "inter_op_threads": 1,
        "model_sha256": model_info["sha256"],
        "inputs_sha256": corpus_info["sha256"],
        "inputs_manifest_sha256": sha256(input_path.with_suffix(".json")),
        "image_ids": ids,
        "logits_shape": list(logits.shape),
        "logits_dtype": str(logits.dtype),
        "rtol": RTOL,
        "atol": ATOL,
        "pytorch_vs_onnx": source_report,
        "batches_vs_single": batch_reports,
    }
    reference_path = CORPUS / "reference_logits.npy"
    if source_report["allclose"] and all(batch["allclose"] for batch in batch_reports.values()):
        temporary = CORPUS / "reference_logits.tmp.npy"
        np.save(temporary, logits, allow_pickle=False)
        temporary.replace(reference_path)
        report["logits_sha256"] = sha256(reference_path)
    report["passed"] = "logits_sha256" in report
    write_manifest(CORPUS / "correctness.json", report)
    print(f"PyTorch vs ONNX: {source_report}")
    print(f"Batch checks: {batch_reports}")
    if not report["passed"]:
        raise SystemExit("Correctness checks failed; see correctness.json")


if __name__ == "__main__":
    main()
