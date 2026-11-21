import onnx
import torch
import torchvision

from preparation import MODEL, OPSET, WEIGHTS, load_source, sha256, write_manifest


def main():
    torch.set_num_threads(1)
    model, weights_hash = load_source()
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL.with_suffix(".tmp")
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.zeros((1, 3, 224, 224), dtype=torch.float32),),
            temporary,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "N"}, "logits": {0: "N"}},
            opset_version=OPSET,
            dynamo=False,
        )
    onnx.checker.check_model(str(temporary), full_check=True)
    temporary.replace(MODEL)
    write_manifest(
        MODEL.with_suffix(".json"),
        {
            "architecture": "resnet18",
            "weights": str(WEIGHTS),
            "weights_url": WEIGHTS.url,
            "weights_sha256": weights_hash,
            "opset": OPSET,
            "sha256": sha256(MODEL),
            "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__, "onnx": onnx.__version__},
        },
    )
    print(f"{MODEL.name}: {sha256(MODEL)}")


if __name__ == "__main__":
    main()
