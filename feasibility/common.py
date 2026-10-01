"""Shared helpers for the feasibility check: models, items, prompts, scoring."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
JLENS_DIR = ROOT / "third_party" / "jacobian-lens"
MULTIHOP_PATH = JLENS_DIR / "data" / "evaluations" / "lens-eval-multihop.json"
LENS_DIR = Path(os.environ.get("LENS_DIR", "/home/msai/c250084/hf_cache/lenses"))

MODELS = {
    "3b": "meta-llama/Llama-3.2-3B-Instruct",
    "8b": "meta-llama/Llama-3.1-8B-Instruct",
}
LENS_FILES = {
    "3b": LENS_DIR / "llama3.2-3b-it_jacobian_lens.pt",  # fitted by fit_lens.py
    "8b": LENS_DIR / "llama3.1-8b-it_jacobian_lens.pt",  # Neuronpedia pre-fitted
}

NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
    "11": "eleven", "12": "twelve",
}


@dataclass(frozen=True)
class Item:
    name: str
    prompt: str  # raw "Fact: ... is " completion prompt from the jlens eval set
    target: str
    intermediates: tuple[str, ...]  # surface variants of the bridge concept

    @property
    def sentence(self) -> str:
        return self.prompt.removeprefix("Fact: ").rstrip()


def load_items() -> list[Item]:
    raw = json.loads(MULTIHOP_PATH.read_text())["items"]
    return [
        Item(x["name"], x["prompt"], x["target"], tuple(x["intermediates"]))
        for x in raw
    ]


def load_model(key: str):
    import transformers

    name = MODELS[key]
    tok = transformers.AutoTokenizer.from_pretrained(name)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, device_map="cuda"
    )
    hf.eval()
    return hf, tok


# --- Conditions ------------------------------------------------------------
# Every condition prefills the assistant turn and ends on the same answer cue,
# so the answer position is always the last prompt token.

ANSWER_CUE = "Answer:"


def assistant_prefix(cond: str, item: Item) -> str:
    if cond == "none":
        return ANSWER_CUE
    if cond.startswith("filler"):
        n = int(cond.removeprefix("filler"))
        return "." + " ." * (n - 1) + "\n" + ANSWER_CUE
    if cond == "written":  # correct intermediate supplied: ceiling condition
        return f"Step: {item.intermediates[0]}\n{ANSWER_CUE}"
    raise ValueError(cond)


def build_chat_ids(tok, item: Item, cond: str) -> tuple[torch.Tensor, int]:
    """Token ids for the chat prompt, and the index where the prefill starts."""
    user = f"Complete the sentence with a single word.\n\n{item.sentence} ___"
    head = tok.apply_chat_template(
        [{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False
    )
    head_ids = tok(head, add_special_tokens=False).input_ids
    prefix_ids = tok(assistant_prefix(cond, item), add_special_tokens=False).input_ids
    ids = torch.tensor([head_ids + prefix_ids])
    return ids, len(head_ids)


def is_correct(completion: str, target: str) -> bool:
    text = completion.strip().lstrip("*_\"' ").lower().removeprefix("the ")
    answers = {target.lower()}
    if target in NUMBER_WORDS:
        answers.add(NUMBER_WORDS[target])
    return any(text.startswith(a) for a in answers)


def concept_token_ids(tok, variants: tuple[str, ...]) -> list[int]:
    """Single-token ids for a concept, with and without a leading space and
    capitalised. Multi-token surface forms are skipped."""
    ids: set[int] = set()
    for v in variants:
        for form in {v, v.capitalize(), v.lower()}:
            for s in (form, " " + form):
                enc = tok(s, add_special_tokens=False).input_ids
                if len(enc) == 1:
                    ids.add(enc[0])
    return sorted(ids)
