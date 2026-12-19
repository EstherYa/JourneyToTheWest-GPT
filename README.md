# JourneyToTheWest-GPT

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
| baseline | 128 | 192 | 16 | 4250 | 4.2813 | 3.2998 | 4.3135 |
| ctx256 | 256 | 192 | 8 | 4750 | 4.3293 | 3.4101 | 4.3343 |
| emb288 | 128 | 288 | 16 | 4500 | 4.2887 | 2.9472 | 4.3138 |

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
