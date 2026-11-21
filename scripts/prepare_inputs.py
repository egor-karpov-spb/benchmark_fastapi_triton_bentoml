import hashlib
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image

from preparation import CACHE, CORPUS, WEIGHTS, download, sha256, write_manifest

DATASET_RECORD = "https://zenodo.org/records/7711810"
ARCHIVE_REVISION = "c9e8d248e179c7eb70e3a5783e8864273215d61d"
ARCHIVE_URL = f"https://huggingface.co/datasets/torchgeo/eurosat/resolve/{ARCHIVE_REVISION}/EuroSAT.zip"
ARCHIVE_SHA256 = "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"
CORPUS_SIZE = 64


def image_id(member):
    return "/".join(PurePosixPath(member).parts[-2:])


def image_order(member):
    return hashlib.sha256(image_id(member).encode("utf-8")).hexdigest()


def main():
    torch.set_num_threads(1)
    dataset = CACHE / "EuroSAT.zip"
    download(ARCHIVE_URL, dataset)
    if sha256(dataset) != ARCHIVE_SHA256:
        raise ValueError("EuroSAT archive SHA-256 differs from the pinned revision")
    preprocess = WEIGHTS.transforms()
    tensors = np.empty((CORPUS_SIZE, 3, 224, 224), dtype=np.float32)
    records = []
    with ZipFile(dataset) as archive:
        members = [
            name for name in archive.namelist()
            if name.lower().endswith(".jpg") and not name.startswith("__MACOSX/")
        ]
        selected = sorted(members, key=image_order)[:CORPUS_SIZE]
        if len({image_id(member) for member in selected}) != CORPUS_SIZE:
            raise ValueError("EuroSAT archive does not include enough distinct images")
        for position, member in enumerate(selected):
            content = archive.read(member)
            with Image.open(BytesIO(content)) as image:
                tensors[position] = preprocess(image.convert("RGB")).numpy()
            records.append(
                {
                    "id": image_id(member),
                    "archive_member": member,
                    "image_sha256": hashlib.sha256(content).hexdigest(),
                }
            )

    if not np.isfinite(tensors).all():
        raise ValueError("After preprocessing, at least one tensor is non-finite")
    CORPUS.mkdir(parents=True, exist_ok=True)
    temporary = CORPUS / "inputs.tmp.npy"
    output = CORPUS / "inputs.npy"
    np.save(temporary, tensors, allow_pickle=False)
    temporary.replace(output)
    write_manifest(
        CORPUS / "inputs.json",
        {
            "dataset": "EuroSAT RGB, Sentinel-2 imagery",
            "dataset_record": DATASET_RECORD,
            "archive_url": ARCHIVE_URL,
            "archive_revision": ARCHIVE_REVISION,
            "archive_sha256": ARCHIVE_SHA256,
            "dataset_terms": "https://github.com/phelber/EuroSAT#license",
            "selection": "First 64 JPEGs ordered by SHA-256 of their UTF-8 category/filename IDs",
            "preprocessing": {
                "preset": str(WEIGHTS),
                "color": "RGB",
                "resize_short_side": preprocess.resize_size[0],
                "interpolation": preprocess.interpolation.value,
                "center_crop": preprocess.crop_size[0],
                "mean": preprocess.mean,
                "std": preprocess.std,
            },
            "versions": {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "pillow": PIL.__version__,
                "numpy": np.__version__,
            },
            "shape": list(tensors.shape),
            "dtype": str(tensors.dtype),
            "sha256": sha256(output),
            "images": records,
        },
    )
    print(f"{len(records)} images: {sha256(output)}")


if __name__ == "__main__":
    main()
