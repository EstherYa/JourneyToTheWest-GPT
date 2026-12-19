"""Generate character-level text from a locally trained GPT checkpoint."""
import math
import pickle
from contextlib import nullcontext
from pathlib import Path

import torch
from model import GPTConfig, GPT

# Project defaults. Override with configurator.py arguments as before.
init_from = "resume"
out_dir = "outputs/journey_to_west"
start = "孙悟空道："
num_samples = 3
max_new_tokens = 300
temperature = 0.8
top_k = 30
seed = 1337
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
    if device == "cuda" else "float32"
)
compile = False


def validate_sampling_parameters(temperature, top_k, num_samples, max_new_tokens):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than 0.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if num_samples <= 0 or max_new_tokens <= 0:
        raise ValueError("num_samples and max_new_tokens must be greater than 0.")


def encode_prompt(prompt, stoi):
    if not prompt:
        raise ValueError("The prompt is empty. Supply --start with at least one character.")
    missing = sorted(set(prompt) - set(stoi))
    if missing:
        examples = ", ".join(repr(ch) for ch in missing[:12])
        raise ValueError(
            f"Prompt contains characters outside this model's vocabulary: {examples}. "
            "Use characters from the training corpus."
        )
    return [stoi[ch] for ch in prompt]


def load_character_codec(meta_path, vocab_size):
    if not meta_path.is_file():
        raise ValueError(
            f"Missing tokenizer metadata: {meta_path}. "
            "Run the original data preparation script with the same corpus; "
            "a different vocabulary must not be used with this checkpoint."
        )
    # Only load metadata produced by this project's trusted local preparation step.
    with meta_path.open("rb") as f:
        meta = pickle.load(f)
    if not isinstance(meta, dict):
        raise ValueError("Tokenizer metadata must be a dictionary.")
    stoi, itos = meta.get("stoi"), meta.get("itos")
    if (not isinstance(stoi, dict) or not isinstance(itos, dict)
            or meta.get("vocab_size") != vocab_size
            or len(stoi) != vocab_size or len(itos) != vocab_size
            or set(itos) != set(range(vocab_size))
            or any(itos.get(i) != ch for ch, i in stoi.items())):
        raise ValueError("Tokenizer vocabulary is inconsistent with the checkpoint.")
    return stoi, itos


def main():
    try:
        validate_sampling_parameters(temperature, top_k, num_samples, max_new_tokens)
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available. Use --device=cpu --dtype=float32.")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is not available. Choose mps or cpu with --dtype=float32.")
        if dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError("dtype must be float32, bfloat16, or float16.")

        torch.manual_seed(seed)
        device_type = "cuda" if device.startswith("cuda") else "cpu"
        if device_type == "cuda":
            torch.cuda.manual_seed(seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        ptdtype = {
            "float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16
        }[dtype]
        ctx = (
            nullcontext() if device_type == "cpu"
            else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
        )

        if init_from == "resume":
            ckpt_path = Path(out_dir) / "ckpt.pt"
            if not ckpt_path.is_file():
                raise ValueError(
                    f"Checkpoint not found: {ckpt_path}. Train the model or select --out_dir."
                )
            # Load only the project's trusted, locally trained checkpoints.
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
            gptconf = GPTConfig(**checkpoint["model_args"])
            dataset = checkpoint.get("config", {}).get("dataset")
            if not dataset:
                raise ValueError("Checkpoint does not identify its dataset/tokenizer.")
            meta_path = Path("data") / dataset / "meta.pkl"
            stoi, itos = load_character_codec(meta_path, gptconf.vocab_size)
            print(f"Loading meta from {meta_path}...")
            model = GPT(gptconf)
            state_dict = checkpoint["model"]
            unwanted_prefix = "_orig_mod."
            for k in list(state_dict):
                if k.startswith(unwanted_prefix):
                    state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            model.load_state_dict(state_dict)
            def encode(prompt):
                return encode_prompt(prompt, stoi)
            def decode(ids):
                return "".join(itos[i] for i in ids)
        elif init_from.startswith("gpt2"):
            # Optional upstream nanoGPT functionality, not the Chinese project default.
            import tiktoken
            model = GPT.from_pretrained(init_from, dict(dropout=0.0))
            enc = tiktoken.get_encoding("gpt2")
            def encode(prompt):
                return enc.encode(prompt, allowed_special={"<|endoftext|>"})
            decode = enc.decode
        else:
            raise ValueError("init_from must be resume or a supported gpt2 variant.")

        prompt = start
        if start.startswith("FILE:"):
            prompt = Path(start[5:]).read_text(encoding="utf-8")
        start_ids = encode(prompt)
        if not start_ids:
            raise ValueError("The prompt must contain at least one token.")

    except (ValueError, OSError, KeyError, TypeError, pickle.UnpicklingError) as exc:
        raise SystemExit(f"Sampling error: {exc}") from None

    model.eval()
    model.to(device)
    if compile:
        model = torch.compile(model)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    with torch.no_grad(), ctx:
        for _ in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            print(decode(y[0].tolist()))
            print("---------------")


if __name__ == "__main__":
    # The upstream configurator modifies this module's global configuration.
    exec(open("configurator.py", encoding="utf-8").read())
    main()
