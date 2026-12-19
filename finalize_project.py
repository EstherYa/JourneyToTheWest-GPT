#!/usr/bin/env python3
"""Prepare a reproducible v0.1 release of JourneyToTheWest-GPT.
Run from the local project root: python finalize_project.py
Does not train models, modify configs, or publish anything.
"""
from pathlib import Path
import csv
import io
import math
import platform
import re
import sys
import importlib.metadata as md

ROOT = Path.cwd()
EXPERIMENTS = [
    ("baseline", "Baseline: C=128, d=192", "training.log", "config/train_journey_to_west.py", "outputs/journey_to_west", 128, 192, 16),
    ("ctx256", "Context 256", "training_ctx256.log", "config/train_journey_to_west_ctx256.py", "outputs/journey_to_west_ctx256", 256, 192, 8),
    ("emb288", "Embedding 288", "training_emb288.log", "config/train_journey_to_west_emb288.py", "outputs/journey_to_west_emb288", 128, 288, 16),
]
PATTERN = re.compile(r"^step\s+(\d+):\s*train loss\s+([\d.]+),\s*val loss\s+([\d.]+)", re.M)
REQUIRED = ["model.py", "train.py", "sample.py", "configurator.py", "plot_loss.py", "LICENSE", "data/journey_to_west/prepare.py"]
required = REQUIRED + [f for e in EXPERIMENTS for f in (e[2], e[3])]
missing = [f for f in required if not (ROOT / f).is_file()]
if missing:
    sys.exit("Run from your JourneyToTheWest-GPT project root. Missing:\n" + "\n".join(missing))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

all_rows = {}
for key, label, log, config, out, context, emb, batch in EXPERIMENTS:
    rows = [(int(n), float(t), float(v)) for n, t, v in PATTERN.findall((ROOT / log).read_text(encoding="utf-8", errors="replace"))]
    if [r[0] for r in rows] != list(range(0, 5001, 250)) or not all(math.isfinite(x) for r in rows for x in r[1:]):
        sys.exit(f"{log}: expected a complete run with evaluation steps 0, 250, ..., 5000. Nothing written.")
    all_rows[key] = rows

def csv_text(headers, rows):
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue()

metrics = []
summary = []
table = []
for key, label, log, config, out, context, emb, batch in EXPERIMENTS:
    rows = all_rows[key]
    best = min(rows[1:], key=lambda r: r[2])
    final = rows[-1]
    metrics.extend((key, step, f"{train:.4f}", f"{val:.4f}") for step, train, val in rows)
    summary.append((key, context, emb, batch, context*batch, best[0], f"{best[2]:.4f}", f"{math.exp(best[2]):.4f}", f"{final[1]:.4f}", f"{final[2]:.4f}", f"{final[2]-final[1]:.4f}"))
    table.append(f"| {key} | {context} | {emb} | {batch} | {best[0]} | {best[2]:.4f} | {final[1]:.4f} | {final[2]:.4f} |")

readme = """# JourneyToTheWest-GPT

A from-scratch, character-level Chinese GPT trained on *Journey to the West* on a MacBook Air (Apple M5, 16 GB unified memory).

本项目基于 Karpathy 的 nanoGPT，在《西游记》语料上从随机初始化开始训练小型中文 GPT，探索上下文长度与特征向量维度对预测性能和文本生成的影响。本项目是教育与探索性研究项目，不是面向实际问答的通用语言模型。

## Overview

- Character-level tokenization: 4,490 distinct characters (including punctuation and whitespace).
- Cleaned corpus: 731,648 characters; 90% contiguous training split (658,483 tokens) and 10% validation split (73,165 tokens).
- Decoder-only GPT: token/position embeddings, causal multi-head attention, MLP, residual connections, LayerNorm, tied language-model head.
- Three completed training runs (5,000 iterations each; 2,048 input tokens per optimization step).
- Evaluation: cross-entropy, perplexity, and qualitative text samples.

## Experimental results

| Experiment | Context | Embedding dim | Batch | Best validation step | Best val loss | Final train loss | Final val loss |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(table) + """

![Training and validation loss](results/loss_comparison.png)

Full evaluation records: [metrics.csv](results/metrics.csv). Summary: [summary.csv](results/summary.csv). Qualitative examples: [generated_samples.md](results/generated_samples.md).

### Findings and limitations

- Under the tested budget, increasing context length from 128 to 256 did not improve the best validation loss. Batch size was reduced from 16 to 8 to hold tokens per iteration constant.
- Increasing embedding width from 192 to 288 improved training-set fit but provided no meaningful validation-loss improvement in this single comparison.
- Generated text shows stylistic patterns of classical Chinese fiction. Repetition, character-identity confusion and weak discourse coherence remain.
- These are exploratory experiments with one run per configuration, random-window validation and no independent test set. Small differences in validation loss are not statistically established. Character vocabulary was built from the complete corpus, following the nanoGPT character-level example. More rigorous experiments should use a fixed evaluation protocol, repeated seeds and a separately held-out test set.
- The original text file was supplied locally; its exact digital edition and redistribution provenance have not been confirmed. The corpus and model checkpoints are intentionally excluded from the repository. Exact reproduction requires the same local corpus; using another edition can change results.

## Quick start

Create an environment (Python 3.12 was used in the original setup):

```bash
conda create -n journey-gpt python=3.12 -y
conda activate journey-gpt
python -m pip install -r requirements.txt
```

Obtain a suitable, lawfully usable UTF-8 simplified Chinese edition of the novel. Place it at:

`data/journey_to_west/journeytothewest_utf8.txt`

Then prepare the data (the project's current preparation script expects the local text):

```bash
python data/journey_to_west/prepare.py
```

The following configurations use Apple Silicon MPS and float32. On other machines, choose an appropriate device; CPU training may be much slower.

```bash
python -u train.py config/train_journey_to_west.py 2>&1 | tee training.log
# Alternative runs:
python -u train.py config/train_journey_to_west_ctx256.py 2>&1 | tee training_ctx256.log
python -u train.py config/train_journey_to_west_emb288.py 2>&1 | tee training_emb288.log
```

Each run is independent and starts from scratch. The best observed validation checkpoint is kept, rather than necessarily the final iteration. Models are written to separate local directories under `outputs/`.

While training, open a second terminal in the same environment:

```bash
python plot_loss.py training.log
```

Generate text with the baseline after training:

```bash
python sample.py --out_dir=outputs/journey_to_west --device=mps --dtype=float32 --num_samples=3 --max_new_tokens=300 --start="孙悟空道：" --temperature=0.8 --top_k=30
```

The model is a text continuation model, not instruction-tuned. The prompt must contain only characters in its vocabulary.

Regenerate comparison plots and tables (requires all three local training logs):

```bash
python finalize_project.py
```

## Project layout

```text
JourneyToTheWest-GPT/
├── config/                     # Three experiment configurations
├── data/journey_to_west/       # Local data preparation
├── results/                    # Sanitized metrics, curves and examples
├── outputs/                    # Local checkpoints (not tracked)
├── model.py
├── train.py
├── sample.py
├── configurator.py
├── plot_loss.py
├── finalize_project.py
├── requirements.txt
└── LICENSE
```

## Credits and license

Based on [Karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), distributed under the MIT License. The original copyright notice and license are retained in `LICENSE`. Dataset rights are separate from the code license.
"""

samples = """# Representative generation excerpts

All excerpts below are from runs supplied during project development. They are the beginnings of the first continuation in each condition, not claims of a quantitative language-quality benchmark. Prompt: `孙悟空道：`; top-k: 30; requested length: 300 new characters. The excerpts are intentionally shortened.

## Baseline, temperature 0.8

> 孙悟空道：“悟空，你可是个甚么？”菩萨接道：“你是孙悟空行者的，却不是我的。”行者道：“你也没有此话。我在我这里修行者，但只是走了，我不知一个甚么，我那个是我们的怪，敢要不要拿他！”

## Baseline, temperature 0.5

> 孙悟空道：“你这个猴子，你怎么只说出来，你只是个猴子！”行者道：“我是我的。”八戒道：“你不认得我，你且在我这里。”行者道：“你是不是。”八戒道：“我那里话。”

## Context 256, temperature 0.8

> 孙悟空道：“悟空，你可是个甚么？”菩萨才道：“你且休说话说，等我去看！”菩萨道：“菩萨，你既如今不认得我，我这等说你看你可是个甚么？”

## Embedding 288, temperature 0.8

> 孙悟空道：“悟空，你那里去？”悟空道：“你不看。”众僧道：“既如此，我们都在这里，不曾见那个长嘴脸，好歹人走了。他两个在马上，不知是妖邪，被他那怪拿住。你且坐着，等老孙到他洞里坐着。”

The samples show learned stylistic and lexical patterns, as well as repetition, confused speaker identities and limited narrative coherence.
"""

ignore = """# JourneyToTheWest-GPT: local data, weights, logs, and secrets
outputs/
out*/
*.pt
*.pth
*.ckpt
*.safetensors
*.bin
*.pkl
*.log
data/journey_to_west/*.txt
data/journey_to_west/*.zip
__pycache__/
*.py[cod]
.DS_Store
.venv/
venv/
.env
.env.*
*.pem
"""
req = "torch>=2.0\nnumpy\ntiktoken\nmatplotlib\nrequests\n"
env = [f"Python: {platform.python_version()}", f"OS: {platform.system()} {platform.release()}", f"Architecture: {platform.machine()}"]
for dep in ("torch", "numpy", "tiktoken", "matplotlib", "requests"):
    try:
        env.append(f"{dep}=={md.version(dep)}")
    except md.PackageNotFoundError:
        env.append(f"{dep}: not installed")
env.append("Recorded at release preparation; not proof of historical training dependency versions.")
planned = {
    "README.md": readme,
    "requirements.txt": req,
    "results/metrics.csv": csv_text(["experiment", "step", "train_loss", "val_loss"], metrics),
    "results/summary.csv": csv_text(["experiment", "context", "embedding", "batch", "tokens_per_iteration", "best_val_step", "best_val_loss", "best_val_perplexity", "final_train_loss", "final_val_loss", "final_gap"], summary),
    "results/generated_samples.md": samples,
    "results/environment.txt": "\n".join(env) + "\n",
}
# Never overwrite existing hand-written project files. Results can be regenerated.
for name in ("README.md", "requirements.txt"):
    p = ROOT / name
    if p.is_file() and p.read_text(encoding="utf-8") != planned[name]:
        alt = {"README.md":"README.release-draft.md", "requirements.txt":"requirements.release-draft.txt"}[name]
        planned[alt] = planned.pop(name)
        print(f"Preserved existing {name}; new draft is {alt}")

# Keep any existing ignore rules and append the release safety rules once.
gitignore = ROOT / ".gitignore"
old = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
if ignore not in old:
    planned[".gitignore"] = (old.rstrip() + "\n\n" if old.strip() else "") + ignore

for name, content in planned.items():
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print(f"Written: {name}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
colors = ["#3264B0", "#198574", "#CB692E"]
for ax, col, title in [(axes[0], 1, "Training loss"), (axes[1], 2, "Validation loss")]:
    for (key, label, *_), color in zip(EXPERIMENTS, colors):
        rows = all_rows[key]
        ax.plot([r[0] for r in rows], [r[col] for r in rows], label=label, color=color, lw=2, marker="o", ms=2.8)
    ax.set(title=title, xlabel="Iteration", ylabel="Cross-entropy loss")
    ax.grid(alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
fig.suptitle("JourneyToTheWest-GPT | Three experiments", fontsize=15, fontweight="bold")
fig.savefig(ROOT / "results/loss_comparison.png", dpi=220, bbox_inches="tight")
fig.savefig(ROOT / "results/loss_comparison.svg", bbox_inches="tight")
plt.close(fig)
print("Written: results/loss_comparison.png and .svg")
print("Complete. Review README and results, then initialize Git. No training or upload performed.")
