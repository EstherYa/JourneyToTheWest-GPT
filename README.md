# JourneyToTheWest-GPT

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
| baseline | 128 | 192 | 16 | 3,543,360 | 4250 | 4.2813 | 3.2998 | 4.3135 |
| ctx256 | 256 | 192 | 8 | 3,567,936 | 4750 | 4.3293 | 3.4101 | 4.3343 |
| emb288 | 128 | 288 | 16 | 7,305,696 | 4500 | 4.2887 | 2.9472 | 4.3138 |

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
