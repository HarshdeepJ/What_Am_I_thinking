"""Fit a Jacobian lens for one model. Resumable: rerun the same command after
a timeout and it continues from the checkpoint.

Usage: python fit_lens.py --model 3b --n_prompts 400
"""

import argparse
import json

import jlens
from common import LENS_FILES, ROOT, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n_prompts", type=int, default=400)
ap.add_argument("--dim_batch", type=int, default=32)
args = ap.parse_args()

prompts = json.loads((ROOT / "data" / "lens_fit_prompts.json").read_text())[: args.n_prompts]
hf, tok = load_model(args.model)
model = jlens.from_hf(hf, tok)
print(model, flush=True)

out = LENS_FILES[args.model]
out.parent.mkdir(parents=True, exist_ok=True)
lens = jlens.fit(
    model,
    prompts,
    dim_batch=args.dim_batch,
    max_seq_len=128,
    checkpoint_path=str(out.with_suffix(".ckpt.pt")),
    checkpoint_every=10,
)
lens.save(str(out))
print(f"Saved {lens} to {out}")
