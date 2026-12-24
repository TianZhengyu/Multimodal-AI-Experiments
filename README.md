# 多模态课程作业

| 作业 | 内容 | 成果 |
| --- | --- | --- |
| [作业一](Experiment1/README.md) | 图像噪声标签检测 | [50 条修正结果](Experiment1/noisy_labels.json) · [前后对照图](Experiment1/comparison.jpg) · [下载后打开 HTML 报告](Experiment1/report.html) |
| [作业二](Experiment2/Experiment2.md) | 本地论文与图片管理 | [源码](Experiment2/) · [论文演示](Experiment2/docs/papers.png) · [图片演示](Experiment2/docs/images.png) |

## 作业一 · 复现实验

将课程原始压缩包放到 `Experiment1/Experiment1_Image.zip`，包内保留 `Experiment1_Image/` 目录。下列命令从仓库根目录执行。

```powershell
python -m pip install pillow
python Experiment1/detect.py
```

脚本按文件名前缀将 441 张图片分为 97 组，以组内多数标签推断类别，重新生成 JSON、两张复核图及对照图。该方法依赖文件命名规则。可单独运行以下 CLIP 零样本实验，生成候选列表 `Experiment1/clip_candidates.json`，与上述结果对照。

```powershell
python -m pip install torch transformers
python Experiment1/clip_check.py
```

## 作业二 · 本地 AI 文献与图像管理助手

以下命令均从仓库根目录执行。请自备样例论文和图片，下载地址见[作业附录](Experiment2/Experiment2.md)。模型和数据库保存在 Experiment2 目录内。


用一句话查找论文段落和照片，或按自定义主题整理 PDF。模型在 CPU 上运行，文档、图片和向量留在本地。支持递归建库、按论文去重、页码与原文预览、纯路径输出、单篇和批量归档。

### 安装

建议 Python 3.10–3.12，8 GB 内存。在仓库根目录执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --help
```

macOS/Linux 使用 `source .venv/bin/activate` 激活环境。第一次使用各功能时从 Hugging Face 下载所需文件，全部模型约 290 MB，保存在 models/。如默认站点不可达，可在 PowerShell 中设置 `$env:HF_ENDPOINT="https://hf-mirror.com"` 后重试。模型齐全后可断网运行。执行 `python -m unittest discover -s Experiment2 -v` 检查路径保护、中英文本匹配和 CLIP 文本编码。

### 使用

将下面的 sample 替换成实际论文目录。建库只读取原文件。搜索默认取前 5 个文件，分数越高越相关，分数不代表概率。

```powershell
python main.py index_papers sample
python main.py search_paper "Transformer 的核心架构是什么？" -k 1
python main.py search_paper "image recognition" --files-only -k 3
```

归档会移动文件并建索引。建议先用 --dry-run 预览，确认后去掉该参数。单篇默认在原文件所在目录下分类，批量默认以输入目录为根。可用 --output 指定同一磁盘上的目标目录。已在对应目录的文件保持原位，同名文件追加 _1、_2 等后缀。主题用英文逗号分隔，支持中文或英文，跨领域论文只选分数最高的一类。

```powershell
python main.py add_paper sample/ppo.pdf --topics "CV,NLP,RL"
python main.py organize_papers sample --topics "CV,NLP,RL" --dry-run
python main.py organize_papers sample --topics "CV,NLP,RL"
```

图片支持 JPEG、PNG、WebP、BMP、TIFF。CLIP 适合英文描述。中文仅对 encoder.py 中列出的短语进行精确翻译，例如“长颈鹿”“海边的日落”。其他描述建议使用英文。

```powershell
python main.py index_images coco128/images/train2017
python main.py search_image "长颈鹿" -k 3
python main.py search_image "a train on railway tracks" -k 3
```

### 实现与限制

- pypdf 按页提取文本，按 300 字符切段，相邻段重叠 60 字符。扫描版需先 OCR。多语言 [MiniLM](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2) 对每段最多编码 128 个 token，按注意力掩码平均池化。按每篇最高余弦相似度返回段落和 PDF 页序。归档使用前六段与主题的平均相似度，内置 CV、NLP、RL 的英文释义。
- [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32) 将中心裁剪后的 224×224 图片和查询编码到同一向量空间。ONNX Runtime 加载量化模型，NumPy 计算归一化向量点积。
- SQLite 文件 library.sqlite 保存绝对路径、片段及向量。重复导入同一路径会替换旧记录。手动修改文件后需重新导入，搜索会跳过已不存在的路径。线性扫描适合课程规模。数据库包含原文，请勿上传。

### 演示报告

使用[作业附录](Experiment2/Experiment2.md)的三篇论文，将 Attention Is All You Need、Deep Residual Learning for Image Recognition、Proximal Policy Optimization Algorithms 分别保存为 sample/attention.pdf、sample/resnet.pdf、sample/ppo.pdf。将 COCO128 解压到项目根目录。在独立的样例目录中运行 `python Experiment2/demo.py` 可依次执行示例并生成 papers.html 和 images.html。脚本会实际归档 sample 中的 PDF。下图是命令真实输出排版后在浏览器中的截图。

#### 论文检索与归档

中文问题命中 Attention 第 2 页，片段提到自注意力。三篇分别进入 NLP、CV、RL。移动后按 image recognition 检索返回新的 CV 路径。这只是三个样例的结果。

![论文检索与分类](Experiment2/docs/papers.png)

#### 以文搜图

![图文匹配结果](Experiment2/docs/images.png)

COCO128 全部 128 张图片成功入库。按排名从左到右展示前三张。“长颈鹿”返回编号 25、72、136，英文火车查询返回 349、151、71。检索后核对 COCO 标注，前三张均含对应类别（分别为 23 和 6）。标注仅用于核验，两个查询的结果不能代表整体准确率。

