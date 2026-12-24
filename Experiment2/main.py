import argparse
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
from pypdf import PdfReader
from encoder import Encoder, ROOT

LABELS = {
    "cv": "computer vision, image recognition, object detection, segmentation",
    "nlp": "natural language processing, machine translation, text and language models",
    "rl": "reinforcement learning, policy optimization, agents and rewards",
}
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def chunks(path):
    for page, obj in enumerate(PdfReader(path).pages, 1):
        text = " ".join((obj.extract_text() or "").split())
        for start in range(0, len(text), 240):
            yield page, text[start:start+300]
            if start + 300 >= len(text):
                break


def classify(path, encoder, topics, vectors):
    from itertools import islice
    parts = list(islice(chunks(path), 6))
    if not parts:
        raise ValueError("无可提取文本")
    scores = encoder.texts([s for _, s in parts]) @ vectors.T
    return topics[int(scores.mean(0).argmax())]


def destination(root, topic, source):
    folder = root / topic
    if folder.resolve().parent != root or folder.is_symlink():
        raise ValueError("主题目录越界")
    target = folder / source.name
    n = 1
    while target != source and (target.exists() or target.is_symlink()):
        target = folder / f"{source.stem}_{n}{source.suffix}"
        n += 1
    return target


def index(db, path, kind, encoder):
    if kind == "image":
        rows = [(0, "", encoder.picture(path))]
    else:
        parts = list(chunks(path))
        if not parts:
            raise ValueError("无可提取文本，扫描件需先 OCR")
        rows = []
        for i in range(0, len(parts), 16):
            batch = parts[i:i+16]
            vectors = encoder.texts([s for _, s in batch])
            rows.extend((p, s, v) for (p, s), v in zip(batch, vectors))
    with db:
        db.execute("DELETE FROM items WHERE path=?", (str(path),))
        db.executemany("INSERT INTO items VALUES (?,?,?,?,?)",
                       [(kind, str(path), p, s, v.astype('f').tobytes()) for p, s, v in rows])


def search(db, kind, args):
    rows = db.execute("SELECT path,page,body,vec FROM items WHERE kind=?", (kind,))
    best = {}
    query = None
    for path, page, body, blob in rows:
        if query is None:
            query = Encoder("prompt" if kind == "image" else "paper").texts([args.value])[0]
        score = float(np.frombuffer(blob, dtype="f") @ query)
        if path not in best or score > best[path][0]:
            best[path] = score, page, body
    hits = [p for p in sorted(best, key=lambda p: -best[p][0]) if Path(p).is_file()]
    if not hits:
        print("索引为空或文件已移走，请先建立索引。", file=sys.stderr)
    for path in hits[:args.top_k]:
        score, page, body = best[path]
        print(path if args.files_only else f"{score:.4f}  {path}")
        if page and not args.files_only:
            print(f"  p.{page}  {body}")


def main():
    parser = argparse.ArgumentParser(description="本地文献与图片助手")
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("index_papers", "index_images", "search_paper", "search_image",
                 "add_paper", "organize_papers"):
        cmd = commands.add_parser(name)
        cmd.add_argument("value", metavar="query" if name.startswith("search") else "path")
        if name.startswith("search"):
            cmd.add_argument("-k", "--top-k", type=int, default=5)
            cmd.add_argument("--files-only", action="store_true")
        elif not name.startswith("index"):
            cmd.add_argument("--topics", required=True)
            cmd.add_argument("--dry-run", action="store_true")
            cmd.add_argument("--output", type=Path)
    args = parser.parse_args()
    db = sqlite3.connect(ROOT / "library.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS items(kind TEXT,path TEXT,page INT,body TEXT,vec BLOB)")
    db.execute("CREATE INDEX IF NOT EXISTS paths ON items(path)")
    kind = "image" if "image" in args.cmd else "paper"
    if args.cmd.startswith("search"):
        if args.top_k < 1 or not args.value.strip():
            parser.error("查询不能为空，k 必须为正")
        return search(db, kind, args)
    base = Path(args.value).resolve()
    if args.cmd == "add_paper":
        if not base.is_file() or base.suffix.lower() != ".pdf":
            parser.error("请输入 PDF 文件路径")
        files = [base]
        base = base.parent
    else:
        if not base.is_dir():
            parser.error("请输入已有目录")
        extensions = IMAGES if kind == "image" else {".pdf"}
        files = sorted(p for p in base.rglob("*") if p.suffix.lower() in extensions
                       and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(base))
    if not files:
        parser.error("目录内没有支持的文件")
    organize = hasattr(args, "topics")
    if organize:
        topics = [t.strip() for t in args.topics.split(",")]
        if any(not t or t.endswith(".") or Path(t).is_reserved()
               or re.search(r'[<>:"/\\|?*\x00-\x1f]', t) for t in topics):
            parser.error("主题必须是有效的单层目录名")
        root = (args.output or base).resolve()
    encoder = Encoder(kind)
    if organize:
        labels = encoder.texts([LABELS.get(t.lower(), t) for t in topics])
    failed = 0
    for path in files:
        try:
            if organize:
                topic = classify(path, encoder, topics, labels)
                target = destination(root, topic, path)
                print(f"{path.name} -> {target}", flush=True)
                if args.dry_run:
                    continue
                if target != path:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.rename(target)
                    with db:
                        db.execute("DELETE FROM items WHERE path=?", (str(target),))
                        db.execute("UPDATE items SET path=? WHERE path=?", (str(target), str(path)))
                    path = target
            index(db, path, kind, encoder)
        except Exception as exc:
            failed += 1
            print(f"{path}: {exc}", file=sys.stderr)
    print(f"OK {len(files)-failed}/{len(files)}  failed {failed}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
