"""Build 3-step chain riddles (with their 2- and 1-step truncations).

Two families, every intermediate labelled:
  relational  landmark -> city -> country -> language
              "The main language of the country that contains the city where
               the Eiffel Tower is located is"   (z1 Paris, z2 France, y French)
  arithmetic  ((a + b) x c) + d                   (z1 a+b, z2 (a+b)c, y)

Automatic checks (C1, C2 from the design doc):
  C1  every intermediate and the answer is a single token (with a leading
      space) in the shared Llama 3 tokenizer
  C2  no intermediate appears in the prompt, and none equals the answer
Hop competence (C3) needs the models, so written_cost.py checks it.

Usage: python items_3hop.py   (writes data/items_3hop.json)
"""

import json
import random
import re

import transformers
from common import MODELS, ROOT

# landmark, city, country, language. Checked by C1/C2 here and by both
# models' single-hop answers (C3) before use.
LANDMARKS = [
    ("the Eiffel Tower", "Paris", "France", "French"),
    ("the Louvre", "Paris", "France", "French"),
    ("the Colosseum", "Rome", "Italy", "Italian"),
    ("the Trevi Fountain", "Rome", "Italy", "Italian"),
    ("the Leaning Tower", "Pisa", "Italy", "Italian"),
    ("the Rialto Bridge", "Venice", "Italy", "Italian"),
    ("the Brandenburg Gate", "Berlin", "Germany", "German"),
    ("Schönbrunn Palace", "Vienna", "Austria", "German"),
    ("the Acropolis", "Athens", "Greece", "Greek"),
    ("the Parthenon", "Athens", "Greece", "Greek"),
    ("the Kremlin", "Moscow", "Russia", "Russian"),
    ("Red Square", "Moscow", "Russia", "Russian"),
    ("the Forbidden City", "Beijing", "China", "Chinese"),
    ("Tiananmen Square", "Beijing", "China", "Chinese"),
    ("the Oriental Pearl Tower", "Shanghai", "China", "Chinese"),
    ("Christ the Redeemer", "Rio", "Brazil", "Portuguese"),
    ("the Tokyo Skytree", "Tokyo", "Japan", "Japanese"),
    ("the Fushimi Inari shrine", "Kyoto", "Japan", "Japanese"),
    ("the Hagia Sophia", "Istanbul", "Turkey", "Turkish"),
    ("the Blue Mosque", "Istanbul", "Turkey", "Turkish"),
    ("the Sydney Opera House", "Sydney", "Australia", "English"),
    ("the Space Needle", "Seattle", "America", "English"),
    ("Cloud Gate", "Chicago", "America", "English"),
    ("the Little Mermaid statue", "Copenhagen", "Denmark", "Danish"),
    ("Tivoli Gardens", "Copenhagen", "Denmark", "Danish"),
    ("the Rijksmuseum", "Amsterdam", "Netherlands", "Dutch"),
    ("the Anne Frank House", "Amsterdam", "Netherlands", "Dutch"),
    ("the Prado Museum", "Madrid", "Spain", "Spanish"),
    ("the Alhambra", "Granada", "Spain", "Spanish"),
    ("the Burj Khalifa", "Dubai", "Emirates", "Arabic"),
    ("Gyeongbokgung Palace", "Seoul", "Korea", "Korean"),
    ("Wat Arun", "Bangkok", "Thailand", "Thai"),
    ("the Western Wall", "Jerusalem", "Israel", "Hebrew"),
    ("Hallgrímskirkja church", "Reykjavik", "Iceland", "Icelandic"),
    ("Wawel Castle", "Krakow", "Poland", "Polish"),
    ("the Vasa Museum", "Stockholm", "Sweden", "Swedish"),
    ("the Oslo Opera House", "Oslo", "Norway", "Norwegian"),
    ("the Parliament Hill buildings", "Ottawa", "Canada", "English"),
    ("the Belém Tower", "Lisbon", "Portugal", "Portuguese"),
    ("the Chain Bridge", "Budapest", "Hungary", "Hungarian"),
    ("the Temppeliaukio Church", "Helsinki", "Finland", "Finnish"),
    ("the Hanoi Opera House", "Hanoi", "Vietnam", "Vietnamese"),
    ("the Parliament of Budapest", "Budapest", "Hungary", "Hungarian"),
    ("Big Ben", "London", "England", "English"),
    ("Buckingham Palace", "London", "England", "English"),
    ("the Sagrada Familia", "Barcelona", "Spain", "Spanish"),
    ("the Retiro Park", "Madrid", "Spain", "Spanish"),
    ("the Reichstag building", "Berlin", "Germany", "German"),
    ("the Uffizi Gallery", "Florence", "Italy", "Italian"),
    ("St. Mark's Basilica", "Venice", "Italy", "Italian"),
    ("Notre-Dame Cathedral", "Paris", "France", "French"),
    ("the Arc de Triomphe", "Paris", "France", "French"),
    ("the Bolshoi Theatre", "Moscow", "Russia", "Russian"),
    ("the Summer Palace", "Beijing", "China", "Chinese"),
    ("the Bund waterfront", "Shanghai", "China", "Chinese"),
    ("Sugarloaf Mountain", "Rio", "Brazil", "Portuguese"),
    ("Copacabana beach", "Rio", "Brazil", "Portuguese"),
    ("the Meiji Shrine", "Tokyo", "Japan", "Japanese"),
    ("the Golden Pavilion", "Kyoto", "Japan", "Japanese"),
    ("the Topkapi Palace", "Istanbul", "Turkey", "Turkish"),
    ("the Grand Bazaar", "Istanbul", "Turkey", "Turkish"),
    ("Pike Place Market", "Seattle", "America", "English"),
    ("the Willis Tower", "Chicago", "America", "English"),
    ("the Grand Palace", "Bangkok", "Thailand", "Thai"),
    ("the Nyhavn harbour", "Copenhagen", "Denmark", "Danish"),
    ("the Van Gogh Museum", "Amsterdam", "Netherlands", "Dutch"),
    ("St. Stephen's Cathedral", "Vienna", "Austria", "German"),
    ("the Lotte World Tower", "Seoul", "Korea", "Korean"),
    ("the CN Tower", "Toronto", "Canada", "English"),
]

REL = {
    3: "The main language of the country that contains the city where {x} is located is",
    2: "The main language of the country that contains {z1} is",
    1: "The main language of {z2} is",
}
REL_HOPS = [  # (prompt, target) for each single hop, for the C3 check
    ("The city where {x} is located is", "z1"),
    ("The country that contains {z1} is", "z2"),
    ("The main language of {z2} is", "y"),
]
ARI = {3: "(({a} + {b}) × {c}) + {d} =", 2: "({a} + {b}) × {c} ="}
ARI_HOPS = [("{a} + {b} =", "z1"), ("{z1} × {c} =", "z2"), ("{z2} + {d} =", "y")]


def single_token(tok, word: str) -> bool:
    # Llama 3 never attaches a space to digits, so numbers are checked bare.
    form = word if word.isdigit() else " " + word
    return len(tok(form, add_special_tokens=False).input_ids) == 1


def relational(tok):
    items = []
    for x, city, country, lang in LANDMARKS:
        it = {"family": "relational", "name": f"rel-{city}-{x.split()[-1]}".lower(), "x": x,
              "z1": city, "z2": country, "y": lang}
        it["prompts"] = {k: REL[k].format(**it) for k in REL}
        it["hops"] = [(p.format(**it), it[t]) for p, t in REL_HOPS]
        items.append(it)
    return items


def arithmetic(tok, n: int, seed: int = 0):
    rng, items, seen = random.Random(seed), [], set()
    while len(items) < n:
        a, b, c, d = rng.randint(2, 29), rng.randint(2, 29), rng.randint(3, 9), rng.randint(11, 99)
        z1 = a + b
        z2 = z1 * c
        y = z2 + d
        if y > 999 or (a, b, c, d) in seen:
            continue
        seen.add((a, b, c, d))
        it = {"family": "arithmetic", "name": f"ari-{a}-{b}-{c}-{d}", "a": a, "b": b, "c": c, "d": d,
              "z1": str(z1), "z2": str(z2), "y": str(y)}
        it["prompts"] = {k: ARI[k].format(**it) for k in ARI}
        it["hops"] = [(p.format(**it), it[t]) for p, t in ARI_HOPS]
        items.append(it)
    return items


def checks(tok, it) -> list[str]:
    fails = []
    for k in ("z1", "z2", "y"):
        if not single_token(tok, it[k]):
            fails.append(f"C1 {k}={it[k]!r} not one token")
    for k in ("z1", "z2"):
        if re.search(rf"\b{re.escape(it[k])}\b", it["prompts"][3]) or it[k] == it["y"]:
            fails.append(f"C2 {k}={it[k]!r} leaks")
    return fails


def main():
    tok = transformers.AutoTokenizer.from_pretrained(MODELS["3b"])  # shared with 8B
    kept, dropped = [], []
    for it in relational(tok) + arithmetic(tok, 150):
        fails = checks(tok, it)
        (dropped if fails else kept).append((it, fails))
    for it, fails in dropped:
        print("drop", it["name"], "; ".join(fails))
    out = ROOT / "data" / "items_3hop.json"
    out.write_text(json.dumps([it for it, _ in kept], indent=1, ensure_ascii=False))
    fam = {f: sum(it["family"] == f for it, _ in kept) for f in ("relational", "arithmetic")}
    print(f"kept {fam}, dropped {len(dropped)} -> {out}")


if __name__ == "__main__":
    main()
