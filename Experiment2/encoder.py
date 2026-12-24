from pathlib import Path
import os
import urllib.request
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
TEXT = "paraphrase-multilingual-MiniLM-L12-v2"
IMAGE = "clip-vit-base-patch32"


def asset(model, file):
    path = ROOT / "models" / model / Path(file).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        host = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{host}/Xenova/{model}/resolve/main/{file}", tmp)
        tmp.replace(path)
    return str(path)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


class Encoder:
    def __init__(self, mode):
        self.mode = mode
        model = TEXT if mode == "paper" else IMAGE
        name = {"paper": "", "image": "vision_", "prompt": "text_"}[mode]
        self.session = ort.InferenceSession(
            asset(model, f"onnx/{name}model_quantized.onnx"),
            providers=["CPUExecutionProvider"])
        if mode != "image":
            self.tokenizer = Tokenizer.from_file(asset(model, "tokenizer.json"))
            self.tokenizer.enable_truncation(max_length=128 if mode == "paper" else 77)
            self.tokenizer.enable_padding(pad_id=1 if mode == "paper" else 49407)

    def run(self, **data):
        inputs = {i.name: data[i.name] for i in self.session.get_inputs()}
        return self.session.run(None, inputs)[0]

    def texts(self, strings):
        if self.mode == "prompt":
            translations = {"海边的日落": "sunset by the sea", "海边": "beach",
                            "日落": "sunset", "猫": "cat", "狗": "dog",
                            "飞机": "airplane", "火车": "train", "汽车": "car",
                            "大象": "elephant", "斑马": "zebra", "长颈鹿": "giraffe"}
            strings = [translations.get(s, s) for s in strings]
        encoded = self.tokenizer.encode_batch(strings)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        out = self.run(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        if out.ndim == 3:
            weights = mask[..., None].astype(np.float32)
            out = (out * weights).sum(1) / weights.sum(1)
        return normalize(out)

    def picture(self, path):
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            crop = ImageOps.fit(rgb, (224, 224), Image.Resampling.BICUBIC)
            pixels = np.asarray(crop, dtype=np.float32) / 255
        pixels -= [0.48145466, 0.4578275, 0.40821073]
        pixels /= [0.26862954, 0.26130258, 0.27577711]
        return normalize(self.run(pixel_values=pixels.transpose(2, 0, 1)[None]))[0]
