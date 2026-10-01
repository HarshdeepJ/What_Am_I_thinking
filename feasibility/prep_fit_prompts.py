"""Write lens-fitting prompts to JSON (run on the login node: needs internet).

Mirrors the Neuronpedia settings used for the pre-fitted Llama 3.1 8B lens:
wikitext-103-raw-v1 train, texts truncated to 2000 characters.
"""

import json
import random

from common import ROOT
from datasets import load_dataset

N_PROMPTS = 1000
MIN_CHARS = 600  # comfortably over 128 tokens
MAX_CHARS = 2000

ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
texts = [t.strip() for t in ds["text"] if len(t.strip()) >= MIN_CHARS and not t.strip().startswith("=")]
random.Random(0).shuffle(texts)
prompts = [t[:MAX_CHARS] for t in texts[:N_PROMPTS]]

out = ROOT / "data" / "lens_fit_prompts.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(prompts))
print(f"Wrote {len(prompts)} prompts to {out}")
