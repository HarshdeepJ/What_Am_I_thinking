"""Written cost: how many written steps (and tokens) does each model need?

For every chain in an items file (default data/items_chains.json) and each model:
  hops      each single hop asked alone (C3 hop competence)
  k = 2, 3  the 2- and 3-step versions, answered after b written steps,
            b = 0 .. k-1, either
              prefilled  the correct intermediates are supplied, or
              generated  the model writes the steps itself ("Step n:" lines)
  budget    free reasoning cut off after N tokens
  scoring   forced choice: the argmax next token after "Answer:" over the
            family's possible answers (all numbers 0-999 for arithmetic).
            The free-text answer is kept as free_correct for reference.
  lens      at b = 0 and b = 1 (prefilled), the J-lens rank of every
            intermediate and the answer at the answer position, best over
            the workspace band

Every condition uses the same instruction; only the prefilled assistant text
differs, and every condition ends on "Answer:".

Usage: python written_cost.py --model 8b [--families element calendar] [--limit 10] [--tag _new]
"""

import argparse
import json
import re
import time

import jlens
import torch
from common import LENS_FILES, MODELS, ROOT, concept_token_ids, is_correct, load_model
from run_feasibility import readout

INSTR = (
    "Solve this. If it helps, first write the intermediate results one per line as "
    "'Step 1: <word or number>', 'Step 2: ...', then give the final result as "
    "'Answer: <word or number>'."
)
BAND = (0.5, 0.9)
BUDGETS = [8, 16, 32, 64, 128]  # free-reasoning token budgets


def question(item, k) -> str:
    p = item["prompts"][str(k)]
    return f"{p} ?" if item["family"] == "arithmetic" else f"{p} ___"


def chain(item, k) -> tuple[list[str], str]:
    """(intermediates, answer) of the k-step version."""
    *zs, y = item["chain"][str(k)]
    return zs, y


def step_text(item, k, s) -> str:
    """Natural-language step s (0-based) of the k-step chain, in the style the
    models write their own steps."""
    return item["steps"][str(k)][s]


def step_ok(line: str, target: str) -> bool:
    return bool(re.search(rf"(?<![\w]){re.escape(target)}(?![\w])", line))


def score(completion: str, target: str, exact: bool = False) -> bool:
    if exact:  # e.g. chemical symbols: "O" must not accept "Oxygen"
        words = completion.replace("*", " ").split()
        return bool(words) and words[0].strip(".,;:'\"()") == target
    if target.isdigit():
        m = re.search(r"-?\d+", completion.replace(",", ""))
        return bool(m) and m.group() == target
    return is_correct(completion, target)


class Chat:
    def __init__(self, hf, tok):
        self.hf, self.tok = hf, tok

    def ids(self, user: str, assistant: str) -> torch.Tensor:
        head = self.tok.apply_chat_template([{"role": "user", "content": user}],
                                            add_generation_prompt=True, tokenize=False)
        ids = self.tok(head, add_special_tokens=False).input_ids
        ids += self.tok(assistant, add_special_tokens=False).input_ids
        return torch.tensor([ids], device=self.hf.device)

    def gen(self, user: str, assistant: str, n: int, stop_newline=False) -> str:
        ids = self.ids(user, assistant)
        out = self.hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                               do_sample=False, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return text.split("\n")[0] if stop_newline else text

    @torch.no_grad()
    def forced(self, user: str, assistant: str, cand_ids: list[int]) -> int:
        """The model's answer right now: argmax next token over the family's
        candidate answers (forced choice, immune to answer-format drift)."""
        logits = self.hf(self.ids(user, assistant)).logits[0, -1]
        c = torch.tensor(cand_ids, device=logits.device)
        return cand_ids[int(logits[c].argmax())]


def answer_token(tok, word: str) -> int:
    # digits never carry a leading space in Llama 3; words do
    return tok(word if word.isdigit() else " " + word, add_special_tokens=False).input_ids[0]


def cue(item, k, y: str) -> str:
    """Answer cue. For arithmetic the expression is restated, so the next
    number is the final result: after "Step 1: 29 + 14 = 43", a bare
    "Answer: " makes both models start copying the chain ("43 × 9 = ...")."""
    if item["family"] == "arithmetic":
        return f"Answer: {item['prompts'][str(k)]} "
    return "Answer: " if y.isdigit() else "Answer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--items", default=str(ROOT / "data" / "items_chains.json"))
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    items = all_items = json.loads(open(args.items).read())
    if args.families:
        items = [i for i in items if i["family"] in args.families]
    if args.limit:
        fams = sorted({i["family"] for i in items})
        items = [i for f in fams for i in [j for j in items if j["family"] == f][: args.limit]]
    hf, tok = load_model(args.model)
    chat = Chat(hf, tok)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(str(LENS_FILES[args.model]))
    band = [l for l in lens.source_layers if BAND[0] <= l / model.n_layers < BAND[1]]
    lens.jacobians = {l: lens.jacobians[l].cuda() for l in band}
    lens.source_layers = band

    out_path = ROOT / "results" / "written_cost" / f"{args.model}{args.tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out_path.open("w") as f, torch.no_grad():
        cands = {}
        for fam in {i["family"] for i in items}:
            for k in (2, 3):
                ys = range(1000) if fam == "arithmetic" else {i["chain"][str(k)][-1] for i in all_items if i["family"] == fam}
                cands[(fam, k)] = sorted({answer_token(tok, str(y)) for y in ys})
        for n_item, it in enumerate(items):
            base = {"model": args.model, "item": it["name"], "family": it["family"]}
            ex = it.get("exact", False)
            hops = [score(chat.gen(f"{INSTR}\n\n{p} ?" if it["family"] == "arithmetic" else f"{INSTR}\n\n{p} ___",
                                   "Answer:", 6), t, ex and t == it["chain"]["3"][-1]) for p, t in it["hops"]]
            f.write(json.dumps({**base, "kind": "hops", "hops_correct": hops}) + "\n")

            for k in (2, 3):
                zs, y = chain(it, k)
                user = f"{INSTR}\n\n{question(it, k)}"
                conds = [(0, "none")] + [(b, m) for b in range(1, k) for m in ("prefilled", "generated")]
                conds += [(n, "budget") for n in BUDGETS]
                for b, mode in conds:
                    steps = []
                    if mode == "budget":  # free reasoning, cut off after b tokens
                        text = chat.gen(user, "", b)
                        reasoning, _, after = text.partition("Answer:")
                        n_tok = len(tok(reasoning, add_special_tokens=False).input_ids)
                        prefix = reasoning.rstrip() + "\n\n" if reasoning.strip() else ""
                        comp = after if after.strip() else chat.gen(user, prefix + "Answer:", 16)
                    else:
                        prefix = ""
                        for s in range(b):
                            if mode == "generated":
                                line = chat.gen(user, prefix + f"Step {s + 1}:", 24, stop_newline=True).strip()
                            else:
                                line = step_text(it, k, s)
                            steps.append(line)
                            prefix += f"Step {s + 1}: {line}\n\n"
                        n_tok = len(tok(prefix, add_special_tokens=False).input_ids) if b else 0
                        comp = chat.gen(user, prefix + "Answer:", 16)
                    pick = chat.forced(user, prefix + cue(it, k, y), cands[(it["family"], k)])
                    rec = {**base, "kind": "trial", "k": k, "b": b, "mode": mode,
                           "written_tokens": n_tok, "steps": steps,
                           "steps_correct": [step_ok(l, zs[s]) for s, l in enumerate(steps)],
                           "reasoning": prefix if mode == "budget" else None,
                           "completion": comp, "free_correct": step_ok(comp.strip().split("\n")[0], y),
                           "picked": tok.decode([pick]).strip(), "correct": pick == answer_token(tok, y)}
                    if mode in ("none", "prefilled"):
                        ids = chat.ids(user, prefix + "Answer:")
                        concepts = {f"z{i + 1}": concept_token_ids(tok, (z,)) for i, z in enumerate(zs)}
                        concepts["y"] = concept_token_ids(tok, (y,))
                        r = readout(model, lens, ids, [ids.shape[1] - 1], concepts)
                        rec["band_min_rank"] = {c: min(row[0] for row in r[f"{c}_jlens"]) for c in concepts}
                    f.write(json.dumps(rec) + "\n")
            if n_item % 20 == 0:
                print(f"[{n_item + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
