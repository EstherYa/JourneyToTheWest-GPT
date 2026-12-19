import re
import pickle
import numpy as np
from pathlib import Path

folder = Path(__file__).parent

# 1. 读取本地语料
text = (folder / "journeytothewest_utf8.txt").read_text(
    encoding="utf-8-sig"
)

# 2. 清洗目录残留信息
text = re.sub(
    r"(?m)^(?:《》)?目录[ \t\u3000]+(?=第[一二三四五六七八九十百]+回|附录)",
    "",
    text
).strip()

(folder / "input.txt").write_text(text, encoding="utf-8")

# 3. 构建字符词表
chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 4. 字符转换为 Token ID
ids = np.array(
    [stoi[ch] for ch in text],
    dtype=np.uint16
)

# 5. 划分训练集和验证集
n = int(len(ids) * 0.9)

train_ids = ids[:n]
val_ids = ids[n:]

train_ids.tofile(folder / "train.bin")
val_ids.tofile(folder / "val.bin")

# 6. 保存词表
meta = {
    "vocab_size": vocab_size,
    "stoi": stoi,
    "itos": itos
}

with open(folder / "meta.pkl", "wb") as f:
    pickle.dump(meta, f)

# 7. 输出统计信息
print(f"Corpus characters: {len(text):,}")
print(f"Vocabulary size: {vocab_size:,}")
print(f"Training tokens: {len(train_ids):,}")
print(f"Validation tokens: {len(val_ids):,}")