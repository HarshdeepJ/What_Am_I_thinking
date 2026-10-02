"""Which SOCRATES single hops does each model know?

For every distinct one-hop prompt in SOCRATES v1 (r1(e1): e1 -> bridge e2, and
r2(e2): e2 -> answer e3), ask both models in the usual chat format and score
against the aliases. follow_8b.py --known_only then keeps the 2-hop chains whose
two hops both models answer correctly, so a 2-hop failure is a failure to
compose, not missing knowledge (the SOCRATES paper's filter).

Usage: python hop_filter.py   (writes results/hop_filter/socrates_hops.json)
"""

import ast
import csv
import json
import time

import torch
from common import ROOT, Item, build_chat_ids, load_model
from follow_8b import generate, score

rows = list(csv.DictReader(open(ROOT / "data/external/SOCRATES_v1.csv")))
prompts: dict[str, list[str]] = {}
for r in rows:
    for hop, ent in (("r1(e1).prompt", "e2"), ("r2(e2).prompt", "e3")):
        aliases = {a for g in ast.literal_eval(r[f"{ent}.aliases"]) for a in g}
        aliases |= set(ast.literal_eval(r[f"{ent}.minimal_aliases"])) | {r[f"{ent}.value"]}
        prompts.setdefault(r[hop], set()).update(aliases)
print(f"{len(prompts)} distinct one-hop prompts", flush=True)

out: dict[str, dict[str, bool]] = {p: {} for p in prompts}
for key in ("3b", "8b"):
    hf, tok = load_model(key)
    t0 = time.time()
    with torch.no_grad():
        for n, (p, aliases) in enumerate(prompts.items()):
            ids, _ = build_chat_ids(tok, Item("hop", p, "", ("",)), "none")
            comp = generate(hf, tok, ids.to(hf.device), 10)
            out[p][key] = score(comp, "", False, sorted(aliases))
            if n % 1000 == 0:
                print(f"[{key} {n}/{len(prompts)}] {time.time() - t0:.0f}s", flush=True)
    print(key, "known", sum(v[key] for v in out.values()), "/", len(out), flush=True)
    del hf
    torch.cuda.empty_cache()

path = ROOT / "results" / "hop_filter" / "socrates_hops.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out))
both = sum(out[r["r1(e1).prompt"]]["3b"] and out[r["r1(e1).prompt"]]["8b"]
           and out[r["r2(e2).prompt"]]["3b"] and out[r["r2(e2).prompt"]]["8b"] for r in rows)
print(f"2-hop chains with both hops known by both models: {both} / {len(rows)}")
