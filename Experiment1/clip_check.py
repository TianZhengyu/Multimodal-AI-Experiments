"""Optional independent zero-shot experiment: pip install torch transformers pillow"""
import json
from pathlib import Path
from zipfile import ZipFile
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

root = Path(__file__).resolve().parent
rows = json.loads((root / "experiment_1_infos.json").read_text(encoding="utf8"))
labels = sorted({r["annotation_cls"] for r in rows})
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "openai/clip-vit-base-patch32"
processor = CLIPProcessor.from_pretrained(model_id)
model = CLIPModel.from_pretrained(model_id).eval().to(device)
prompts = ["a photo of a " + label for label in labels]
scores = []
with torch.inference_mode(), ZipFile(root / "Experiment1_Image.zip") as archive:
    for start in range(0, len(rows), 16):
        batch = rows[start:start+16]
        images = []
        for row in batch:
            with archive.open("Experiment1_Image/" + row["filename"]) as f:
                images.append(Image.open(f).convert("RGB"))
        inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
        logits = model(**inputs.to(device)).logits_per_image.cpu()
        for row, values in zip(batch, logits):
            original = labels.index(row["annotation_cls"])
            best = int(values.argmax())
            if original != best:
                scores.append(dict(filename=row["filename"], true_label=labels[best],
                                   margin=float(values[best]-values[original])))
scores.sort(key=lambda r: r["margin"], reverse=True)
(root / "clip_candidates.json").write_text(json.dumps(scores[:50], indent=2), encoding="utf8")
