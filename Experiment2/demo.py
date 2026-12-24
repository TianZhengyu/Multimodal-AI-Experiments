import html
import subprocess
import sys
from pathlib import Path

def report(name, commands):
    page = """<meta charset=utf-8><style>body{background:#101925;color:#e4ecf7;
    font:19px/1.5 Consolas,monospace;padding:24px}pre{white-space:pre-wrap;
    overflow-wrap:anywhere;margin:4px 0 22px;font:inherit}b{color:#6de6ce}</style>"""
    for cmd in commands:
        output = subprocess.check_output([sys.executable, "-Xutf8", "main.py", *cmd],
                                         encoding="utf8")
        print(output)
        page += '<b>$ python main.py ' + html.escape(subprocess.list2cmdline(cmd)) + '</b>'
        page += '<pre>' + html.escape(output) + '</pre>'
        if cmd[0] == "search_image":
            for line in output.splitlines():
                src = Path(line.split(maxsplit=1)[1]).relative_to(Path.cwd()).as_posix()
                page += f'<img style="width:32%;height:190px;object-fit:contain;margin-bottom:16px" src="{html.escape(src)}">'
    Path(name + ".html").write_text(page, encoding="utf8")

if __name__ == "__main__":
    ppo = next(Path("sample").rglob("ppo.pdf"))
    report("papers", [
        ["index_papers", "sample"],
        ["search_paper", "Transformer 的核心架构是什么？", "-k", "1"],
        ["add_paper", ppo.as_posix(), "--topics", "CV,NLP,RL"],
        ["organize_papers", "sample", "--topics", "CV,NLP,RL"],
        ["search_paper", "image recognition", "--files-only", "-k", "1"]])

    report("images", [
        ["index_images", "coco128/images/train2017"],
        ["search_image", "长颈鹿", "-k", "3"],
        ["search_image", "a train on railway tracks", "-k", "3"]])
