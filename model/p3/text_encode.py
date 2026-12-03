"""Offline: encode the wine cards with a frozen pretrained text encoder (no fine-tuning).

    model      intfloat/e5-small-v2, pinned revision (see REVISION)
    input      "query: " + card      (the model card's convention for symmetric similarity)
    pooling    mean over non-padding tokens of the last hidden state, then L2
    truncation max_length = 512 tokens

Needs torch + transformers, which the main pipeline does not need: run this once in any
environment that has them, the rest of P3 only reads the saved arrays.

    python model/p3/textcards.py          # writes results/P3_L2/text/cards_{raw,processed}.jsonl
    python model/p3/text_encode.py        # writes embeddings_*.npy, embedding_ids_*.npy, encoding_meta.json

This script reads the two card files and nothing else from the dataset.
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402

guard.install()

MODEL = "intfloat/e5-small-v2"
REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
PREFIX = "query: "
MAX_LENGTH = 512
BATCH = 32
TEXT_DIR = HERE.parents[1] / "results" / "P3_L2" / "text"


def main():
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(0)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()   # CPU, float32
    load_s = time.perf_counter() - t0
    meta = {"model": MODEL, "revision": REVISION, "prefix": PREFIX, "max_length": MAX_LENGTH,
            "pooling": "mean over attention mask, last hidden state", "normalization": "L2",
            "truncation": "longest_first to max_length (tokens, including [CLS]/[SEP])",
            "fine_tuning": "none (frozen)", "device": "cpu", "dtype": "float32", "batch_size": BATCH,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "model_load_seconds": load_s,
            "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                            "transformers": transformers.__version__, "numpy": np.__version__,
                            "platform": platform.platform()},
            "variants": {}}
    for v in ("raw", "processed"):
        text = (TEXT_DIR / f"cards_{v}.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines()]
        ids = np.array([r["WineID"] for r in rows], dtype=np.int64)
        texts = [PREFIX + r["card"] for r in rows]
        n_tok = np.array([len(x) for x in tok(texts, truncation=False)["input_ids"]])
        t = time.perf_counter()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), BATCH):
                b = tok(texts[i:i + BATCH], max_length=MAX_LENGTH, padding=True, truncation=True, return_tensors="pt")
                h = model(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(e, p=2, dim=1).numpy())
        enc_s = time.perf_counter() - t
        X = np.concatenate(out).astype(np.float32)
        np.save(TEXT_DIR / f"embeddings_{v}.npy", X)
        np.save(TEXT_DIR / f"embedding_ids_{v}.npy", ids)
        meta["variants"][v] = {
            "cards_file": f"cards_{v}.jsonl", "cards_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "n_cards": int(len(rows)), "embedding_dim": int(X.shape[1]),
            "tokens_min": int(n_tok.min()), "tokens_mean": float(n_tok.mean()), "tokens_p95": float(np.percentile(n_tok, 95)),
            "tokens_max": int(n_tok.max()), "tokens_total": int(n_tok.sum()), "cards_truncated": int((n_tok > MAX_LENGTH).sum()),
            "characters_mean": float(np.mean([len(r["card"]) for r in rows])),
            "encode_seconds": enc_s, "encode_ms_per_card": 1e3 * enc_s / len(rows),
            "embeddings_sha256": hashlib.sha256(X.tobytes()).hexdigest()}
        print(v, X.shape, "tokens mean/max", round(n_tok.mean(), 1), n_tok.max(), "encode s", round(enc_s, 2))
    with open(TEXT_DIR / "encoding_meta.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
