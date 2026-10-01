"""At which word of the question does the middle step first reach the J-space?

For every token position of each probe-swap riddle (raw prompt), record the
J-lens rank of the middle step and of the answer at every lens layer. Both
Llamas share a tokenizer, so positions line up one-to-one across models.

Usage: python token_onset.py --model 8b
"""

import argparse
import json

import jlens
import torch
from common import JLENS_DIR, LENS_FILES, ROOT, load_model
from intervene import concept_token
from run_feasibility import ranks_of

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
args = ap.parse_args()

hf, tok = load_model(args.model)
model = jlens.from_hf(hf, tok)
lens = jlens.JacobianLens.load(str(LENS_FILES[args.model]))
lens.jacobians = {l: J.cuda() for l, J in lens.jacobians.items()}
items = json.loads((JLENS_DIR / "data/experiments/probe-swap.json").read_text())["items"]

out = []
with torch.no_grad():
    for x in items:
        ids = {k: concept_token(tok, x[k]) for k in ("intermediate", "answer", "swap_to")}
        logits, _, input_ids = lens.apply(model, x["prompt"].rstrip())
        rec = {"item": x["name"], "n_layers": model.n_layers, "layers": sorted(logits),
               "tokens": [tok.decode([t]) for t in input_ids[0].tolist()]}
        for k, tid in ids.items():
            rec[k] = [ranks_of(logits[l], [tid] if tid is not None else []).tolist() for l in sorted(logits)]
        out.append(rec)

path = ROOT / "results" / "token_onset" / f"{args.model}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out))
print(f"Wrote {len(out)} items to {path}")
