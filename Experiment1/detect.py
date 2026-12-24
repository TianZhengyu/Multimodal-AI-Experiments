import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
rows = json.loads((root / "experiment_1_infos.json").read_text(encoding="utf8"))
groups = defaultdict(list)
for row in rows:
    groups[row["filename"].split("_")[0]].append(row)
assert len(set(r["filename"] for r in rows)) == len(rows) == 441
assert len(groups) == 97
result = []
with ZipFile(root / "Experiment1_Image.zip") as archive:
    for i, (key, group) in enumerate(sorted(groups.items())):
        counts = Counter(r["annotation_cls"] for r in group)
        label, votes = counts.most_common(1)[0]
        assert list(counts.values()).count(votes) == 1
        if i % 50 == 0:
            sheet = Image.new("RGB", (1200, 1250), "white")
            draw = ImageDraw.Draw(sheet)
        x, y = (i % 50 // 10)*240, i%10*125
        draw.text((x,y), label.split(",")[0], "black")
        for j, r in enumerate(group):
            name = r["filename"]
            with archive.open("Experiment1_Image/"+name) as f:
                im = Image.open(f).convert("RGB")
            im.thumbnail((58,52))
            a,b = x+j%4*60,y+16+j//4*54
            if r["annotation_cls"] != label:
                result.append(dict(filename=name,true_label=label))
                draw.rectangle((a,b,a+59,b+53),"red")
            sheet.paste(im,(a+1,b+1))
        if i%50 == 49 or i == len(groups)-1:
            sheet.save(root / f"review{i//50+1}.png")
assert len(result)==50
(root / "noisy_labels.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(len(result),max(map(len,groups.values())))
by_name = {r["filename"]:r["annotation_cls"] for r in rows}
pairs = Image.new("RGB",(1100,1500),"white")
draw = ImageDraw.Draw(pairs)
with ZipFile(root / "Experiment1_Image.zip") as archive:
    for i, item in enumerate(result):
        name = item["filename"]
        with archive.open("Experiment1_Image/"+name) as f:
            im = Image.open(f).convert("RGB")
        im.thumbnail((210,115))
        x,y=i%5*220,i//5*150
        pairs.paste(im,(x,y))
        draw.text((x,y+115),"- "+by_name[name].split(",")[0],"red")
        draw.text((x,y+130),"+ "+item["true_label"].split(",")[0],"green")
pairs.save(root/"comparison.jpg",quality=92)
