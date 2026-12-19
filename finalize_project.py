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
    params = 4490 * emb + context * emb + 6 * (12 * emb * emb + 2 * emb) + emb
    table.append(f"| {key} | {context} | {emb} | {batch} | {params:,} | {best[0]} | {best[2]:.4f} | {final[1]:.4f} | {final[2]:.4f} |")

readme = """# JourneyToTheWest-GPT

**A from-scratch character-level Chinese GPT, trained on Apple Silicon.**

本项目基于 Karpathy 的 nanoGPT，在《西游记》语料上从随机初始化开始训练小型中文 GPT，探索上下文长度与特征向量维度对预测性能和文本生成的影响。本项目是探索性项目，不是面向实际问答的通用语言模型。

| Corpus | Vocabulary | Baseline parameters | Experiments |
|---:|---:|---:|---:|
| 731,648 characters | 4,490 tokens | 3.54M | 3 |

[Architecture](#model-architecture) · [Experiments](#experimental-results) · [Quick start](#quick-start) · [Limitations](#findings-and-limitations)

## Model architecture

The baseline is a decoder-only, causal Transformer trained from random initialization. Each character, including punctuation and whitespace, maps to one token ID.

```mermaid
flowchart TD
    A["Token IDs · B × 128"] --> B["Token embedding + learned positional embedding"]
    B --> C["6 × pre-LayerNorm Transformer blocks"]
    C --> D["Final LayerNorm"]
    D --> E["LM head · shared token embedding weights"]
    E --> F["Logits · 4,490 candidate tokens per position"]
    F --> G["Training: cross-entropy → backpropagation"]
    F --> H["Inference: temperature / top-k → next token"]
```

Inside each block, causal 6-head self-attention and a 4× GELU MLP transform token features with residual connections. The baseline embedding width is 192, and each attention head has width 32. Positional context is learned, not sinusoidal.

### Project workflow

```mermaid
flowchart LR
    A["UTF-8 corpus"] --> B["Clean + encode"]
    B --> C["90% train / 10% validation"]
    C --> D["Train three configurations"]
    D --> E["Best-validation checkpoints"]
    D --> F["Loss comparison"]
    E --> G["Chinese text continuation"]
```

## Experimental results

All three runs used a MacBook Air (Apple M5, 16 GB unified memory), MPS / float32, 6 Transformer blocks, 6 heads, and 2,048 input tokens per optimizer step. Evaluation continued through step 5,000. The 90%/10% contiguous split contains 658,483 training tokens and 73,165 validation tokens.

| Experiment | Context | Embedding dim | Batch | Total parameters | Best validation step | Best val loss | Final train loss | Final val loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(table) + """

Parameter counts include learned position embeddings and count the tied token embedding / LM head only once. The training program's abbreviated parameter display excludes position embeddings.

![Training and validation loss for three experiments](results/loss_comparison.png)

- **Context length:** the 256-character context did not improve the best validation loss in this experiment.
- **Embedding width:** increasing the width from 192 to 288 improved the training loss, but did not meaningfully improve validation loss.

See the [full metrics](results/metrics.csv), [summary / perplexity](results/summary.csv), and [environment record](results/environment.txt).

### Generated example

Baseline, temperature 0.8, top-k 30; the prompt was `孙悟空道：`. This is a shortened example of actual output, not a quotation from the novel:

> 孙悟空道：“悟空，你可是个甚么？”菩萨接道：“你是孙悟空行者的，却不是我的。”

More examples, including temperature 0.5 and the other two model configurations: [generated samples](results/generated_samples.md).

### Findings and limitations

- The model learns observable lexical and stylistic patterns of classical Chinese fiction, but repetition, character-identity confusion and weak discourse coherence remain.
- Batch size was reduced from 16 to 8 for the longer context to hold the number of tokens per optimization step constant; these are not strictly single-variable experiments.
- These are exploratory results with one run per configuration, random-window validation and no independent test set. Small differences in validation loss are not statistically established. The character vocabulary was built from the full corpus, following the nanoGPT character-level example. More rigorous experiments should use fixed evaluation batches, repeated seeds and a separate test set.
- The original text file was supplied locally; its exact digital edition and redistribution provenance have not been confirmed. The corpus and checkpoints are intentionally excluded from the repository. Exact reproduction requires the same local corpus; using another edition may change vocabulary and results.
- Historical results are retained as recorded. The training loop now stops after evaluation at the configured final step, avoiding the upstream script's final extra optimization update.

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/EstherYa/JourneyToTheWest-GPT.git
cd JourneyToTheWest-GPT
conda create -n journey-gpt python=3.12 -y
conda activate journey-gpt
python -m pip install -r requirements.txt
```

Access to the repository is required. See the [recorded dependency versions](results/environment.txt) for the original project environment at release preparation.

### 2. Prepare the corpus

Obtain a suitable, lawfully usable UTF-8 simplified Chinese edition of the novel. Put the text at:

`data/journey_to_west/journeytothewest_utf8.txt`

```bash
python data/journey_to_west/prepare.py
```

The script removes chapter-navigation prefixes, builds the character vocabulary, and writes `input.txt`, `train.bin`, `val.bin` and `meta.pkl`. Keep the metadata from the **same corpus and tokenizer** as the corresponding model checkpoint.

### 3. Train

```bash
python -u train.py config/train_journey_to_west.py 2>&1 | tee training.log
# Alternative runs:
python -u train.py config/train_journey_to_west_ctx256.py 2>&1 | tee training_ctx256.log
python -u train.py config/train_journey_to_west_emb288.py 2>&1 | tee training_emb288.log
```

The named configurations are preserved from the original experiments. For a non-Mac system, override with `--device=cpu --dtype=float32 --compile=False` (CPU may be much slower), or use supported CUDA settings. The unconfigured default training run uses a separate output directory.

Each run selects its best observed validation checkpoint under `outputs/`. To repeat a training run without touching your previous results, choose a new output directory **and a new log filename**; scratch training refuses to overwrite an existing checkpoint on a single device.

```bash
python -u train.py config/train_journey_to_west.py --out_dir=outputs/journey_to_west_repeat 2>&1 | tee training_repeat.log
```

While training, open a second terminal in the same environment and choose the appropriate log:

```bash
python plot_loss.py training.log
python plot_loss.py training_ctx256.log
python plot_loss.py training_emb288.log
```

Run one of these plotting commands at a time.

### 4. Generate text

```bash
python sample.py --out_dir=outputs/journey_to_west --device=mps --dtype=float32 --num_samples=3 --max_new_tokens=300 --start="孙悟空道：" --temperature=0.8 --top_k=30
```

The sampler reports a clear error if a local checkpoint or tokenizer is missing, the tokenizer is inconsistent with the checkpoint, or the prompt contains unseen characters. Only use your own trusted local checkpoint and tokenizer files; the metadata format uses pickle. This is a character-level continuation model, not an instruction-tuned chatbot.

### 5. Reproduce the comparison

With all three original local logs present, run:

```bash
python finalize_project.py
```

This regenerates the metrics tables and comparison plot. It does not retrain the models or upload the raw corpus or weights.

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
