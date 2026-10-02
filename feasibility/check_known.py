"""Ask both models every single hop and every 2-hop riddle of
data/items_known.json (chat format, greedy, alias match). Writes
results/known/checks.json: {item name: {"3b": {"hop1", "hop2", "two_hop"}, "8b": {...}}}.

Usage: python check_known.py
"""

import json
import time

import torch
from common import ROOT, Item, build_chat_ids, load_model
from follow_8b import generate, score

items = json.loads((ROOT / "data/items_known.json").read_text())
cache: dict[str, str] = {}
out = {i["name"]: {} for i in items}
for key in ("3b", "8b"):
    hf, tok = load_model(key)
    cache.clear()
    t0 = time.time()

    def ask(prompt: str) -> str:
        if prompt not in cache:
            ids, _ = build_chat_ids(tok, Item("q", prompt, "", ("",)), "none")
            cache[prompt] = generate(hf, tok, ids.to(hf.device), 10)
        return cache[prompt]

    with torch.no_grad():
        for n, it in enumerate(items):
            (p1, a1), (p2, a2) = it["hops"]
            out[it["name"]][key] = {
                "hop1": score(ask(p1), "", False, a1), "hop2": score(ask(p2), "", False, a2),
                "two_hop": score(ask(it["prompt"]), "", False, it["aliases"]),
                "completion": ask(it["prompt"]),
            }
            if n % 200 == 0:
                print(f"[{key} {n}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    del hf
    torch.cuda.empty_cache()

path = ROOT / "results" / "known" / "checks.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, ensure_ascii=False))
for split in ("train", "test"):
    s = [i for i in items if i["split"] == split]
    known = [i for i in s if all(out[i["name"]][m][h] for m in ("3b", "8b") for h in ("hop1", "hop2"))]
    acc = {m: sum(out[i["name"]][m]["two_hop"] for i in known) for m in ("3b", "8b")}
    print(f"{split}: {len(s)} riddles, {len(known)} with both hops known by both models; "
          f"2-hop correct on those: 3B {acc['3b']}, 8B {acc['8b']}")
