"""Chain riddles in a family-independent format, including two new
shortcut-resistant word families. Writes data/items_chains.json.

Every item carries, for k = 3 and k = 2:
  prompts[k]  the question
  chain[k]    [intermediates..., answer]
  steps[k]    one natural-language sentence per intermediate (the written
              steps that get supplied)
plus hops (the single-hop questions for the C3 check) and exact (answer must
match exactly, e.g. chemical symbols, where "O" must not accept "Oxygen").

Families
  relational  landmark -> city -> country -> language  (memorised shortcuts:
              kept for comparison only)
  arithmetic  ((a + b) x c) + d
  element     counted thing -> number -> element -> chemical symbol
              "the number of legs of a spider" -> 8 -> oxygen -> O
  calendar    holiday -> month -> adjacent month -> month number
              Halloween -> October -> November -> 11

Usage: python items_chains.py
"""

import json
import re

import transformers
from common import MODELS, ROOT
from items_3hop import LANDMARKS, arithmetic, single_token

ELEMENTS = ["hydrogen", "helium", "lithium", "beryllium", "boron", "carbon", "nitrogen", "oxygen",
            "fluorine", "neon", "sodium", "magnesium", "aluminum", "silicon", "phosphorus", "sulfur",
            "chlorine", "argon", "potassium", "calcium", "scandium", "titanium", "vanadium", "chromium",
            "manganese", "iron", "cobalt", "nickel", "copper", "zinc"]
SYMBOLS = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
           "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"]
COUNTS = [  # (what is counted, number)
    ("the number of legs of a spider", 8), ("the number of legs of an insect", 6),
    ("the number of legs of a dog", 4), ("the number of legs of a bird", 2),
    ("the number of arms of an octopus", 8), ("the number of legs of a crab", 10),
    ("the number of sides of a triangle", 3), ("the number of sides of a square", 4),
    ("the number of sides of a pentagon", 5), ("the number of sides of a hexagon", 6),
    ("the number of sides of a heptagon", 7), ("the number of sides of an octagon", 8),
    ("the number of sides of a nonagon", 9), ("the number of sides of a decagon", 10),
    ("the number of days in a week", 7), ("the number of months in a year", 12),
    ("the number of hours in a day", 24), ("the number of letters in the English alphabet", 26),
    ("the number of days in April", 30), ("the number of days in February in a common year", 28),
    ("the number of players on a basketball team on court", 5), ("the number of players on a soccer team on the field", 11),
    ("the number of players on a baseball team on the field", 9), ("the number of players on a volleyball team on court", 6),
    ("the number of strings on a violin", 4), ("the number of strings on a standard guitar", 6),
    ("the number of wheels on a tricycle", 3), ("the number of wheels on a bicycle", 2),
    ("the number of planets in the Solar System", 8), ("the number of continents on Earth", 7),
    ("the number of colors in a rainbow", 7), ("the number of faces of a cube", 6),
    ("the number of edges of a cube", 12), ("the number of vertices of a cube", 8),
    ("the number of pins in ten-pin bowling", 10), ("the number of holes on a standard golf course", 18),
    ("the number of signs of the zodiac", 12), ("the number of members of the Beatles", 4),
    ("the number of seasons in a year", 4), ("the number of rings on the Olympic flag", 5),
    ("the number of cards in one suit of a standard deck", 13), ("the number of pieces each player starts with in chess", 16),
    ("the number of teeth in a full adult human set", 32), ("the number of fingers on one human hand", 5),
    ("the number of legs of a tripod", 3), ("the number of points on a Star of David", 6),
    ("the number of horns on a unicorn", 1), ("the number of humps on a dromedary camel", 1),
    ("the number of Great Lakes in North America", 5),
]
COUNTS = [c for c in COUNTS if 1 <= c[1] <= 30]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
HOLIDAYS = [  # (holiday, month index 0-11); names that contain a month are left out
    ("Halloween", 9), ("Christmas Day", 11), ("Valentine's Day", 1), ("American Independence Day", 6),
    ("New Year's Day", 0), ("Saint Patrick's Day", 2), ("American Thanksgiving", 10), ("Bastille Day", 6),
    ("American Labor Day", 8), ("Groundhog Day", 1), ("Guy Fawkes Night", 10), ("Boxing Day", 11),
    ("American Mother's Day", 4), ("American Father's Day", 5), ("Earth Day", 3), ("Canada Day", 6),
    ("Veterans Day in the United States", 10), ("Columbus Day", 9), ("Presidents' Day", 1),
    ("Memorial Day in the United States", 4), ("Pi Day", 2), ("Leap Day", 1), ("World AIDS Day", 11),
    ("International Women's Day", 2), ("Burns Night", 0), ("Australia Day", 0), ("Anzac Day", 3),
    ("Remembrance Day", 10), ("Saint Andrew's Day", 10), ("Saint George's Day", 3),
    ("Martin Luther King Jr. Day", 0), ("Victoria Day in Canada", 4),
]


def item(family, name, prompts, chain, steps, hops, exact=False, **extra):
    return {"family": family, "name": name, "prompts": prompts, "chain": chain, "steps": steps,
            "hops": hops, "exact": exact, **extra}


def relational():
    out = []
    for x, city, country, lang in LANDMARKS:
        X = x[0].upper() + x[1:]
        out.append(item(
            "relational", f"rel-{city}-{x.split()[-1]}".lower(),
            {"3": f"The main language of the country that contains the city where {x} is located is",
             "2": f"The main language of the country that contains {city} is"},
            {"3": [city, country, lang], "2": [country, lang]},
            {"3": [f"{X} is located in {city}.", f"{city} is in {country}."], "2": [f"{city} is in {country}."]},
            [(f"The city where {x} is located is", city), (f"The country that contains {city} is", country),
             (f"The main language of {country} is", lang)]))
    return out


def arith():
    out = []
    for it in arithmetic(None, 150):
        a, b, c, d, z1, z2, y = it["a"], it["b"], it["c"], it["d"], it["z1"], it["z2"], it["y"]
        out.append(item(
            "arithmetic", it["name"], {"3": it["prompts"][3], "2": it["prompts"][2]},
            {"3": [z1, z2, y], "2": [z1, z2]},
            {"3": [f"{a} + {b} = {z1}", f"{z1} × {c} = {z2}"], "2": [f"{a} + {b} = {z1}"]},
            it["hops"]))
    return out


def element():
    out = []
    for what, n in COUNTS:
        el, sym = ELEMENTS[n - 1], SYMBOLS[n - 1]
        W = what[0].upper() + what[1:]
        out.append(item(
            "element", "el-" + re.sub(r"\W+", "-", what.removeprefix("the number of ")).strip("-"),
            {"3": f"The chemical symbol of the element whose atomic number equals {what} is",
             "2": f"The chemical symbol of the element with atomic number {n} is"},
            {"3": [str(n), el, sym], "2": [el, sym]},
            {"3": [f"{W} is {n}.", f"The element with atomic number {n} is {el}."],
             "2": [f"The element with atomic number {n} is {el}."]},
            [(f"{W} is", str(n)), (f"The element with atomic number {n} is", el),
             (f"The chemical symbol of {el} is", sym)],
            exact=True))
    return out


def calendar():
    out = []
    for h, m in HOLIDAYS:
        for direction, step in (("after", 1), ("before", -1)):
            adj = (m + step) % 12
            out.append(item(
                "calendar", f"cal-{re.sub(r'[^a-z]+', '-', h.lower()).strip('-')}-{direction}",
                {"3": f"The number of the month that comes {direction} the month in which {h} falls is",
                 "2": f"The number of the month that comes {direction} {MONTHS[m]} is"},
                {"3": [MONTHS[m], MONTHS[adj], str(adj + 1)], "2": [MONTHS[adj], str(adj + 1)]},
                {"3": [f"{h} falls in {MONTHS[m]}.", f"The month {direction} {MONTHS[m]} is {MONTHS[adj]}."],
                 "2": [f"The month {direction} {MONTHS[m]} is {MONTHS[adj]}."]},
                [(f"{h} falls in the month of", MONTHS[m]),
                 (f"The month that comes {direction} {MONTHS[m]} is", MONTHS[adj]),
                 (f"The number of the month {MONTHS[adj]} in the calendar is", str(adj + 1))]))
    return out


def checks(tok, it) -> list[str]:
    fails = []
    for k in ("3", "2"):
        *zs, y = it["chain"][k]
        for z in it["chain"][k]:
            if not single_token(tok, z):
                fails.append(f"C1 {z!r} not one token")
        for z in zs:
            if re.search(rf"\b{re.escape(z)}\b", it["prompts"][k], re.I) or z == y:
                fails.append(f"C2 {z!r} leaks into k={k}")
    return sorted(set(fails))


def main():
    tok = transformers.AutoTokenizer.from_pretrained(MODELS["3b"])
    kept, counts = [], {}
    for it in relational() + arith() + element() + calendar():
        fails = checks(tok, it)
        counts.setdefault(it["family"], [0, 0])[bool(fails)] += 1
        if fails:
            if it["family"] != "arithmetic":
                print("drop", it["name"], "; ".join(fails))
        else:
            kept.append(it)
    out = ROOT / "data" / "items_chains.json"
    out.write_text(json.dumps(kept, indent=1, ensure_ascii=False))
    print({f: f"kept {k}, dropped {d}" for f, (k, d) in counts.items()}, "->", out)


if __name__ == "__main__":
    main()
