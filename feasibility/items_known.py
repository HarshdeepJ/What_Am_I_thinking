"""Two-hop riddles over well-known facts, for the follow-the-8B confirmation and
the J-space distillation run. Writes data/items_known.json.

Families (bridge in brackets):
  country   source -> [country] -> capital / currency / language / continent
            sources: landmarks, cities, people (birth country), companies
            (founding country), dishes (country of origin)
  work      famous work -> [its creator] -> creator's birth country

Each item carries its two single-hop prompts with answer aliases, so
known_riddles.py can keep only riddles whose hops both models know. The split
is by bridge country (work family: the creator's country), so the test riddles
never share a country with the training riddles.

Checks: no alias of the answer or the bridge appears in the riddle text.

Usage: python items_known.py
"""

import json
import random
import re

from common import ROOT

# country: (aliases, capital aliases, currency aliases, language aliases, continent aliases)
# None = ambiguous attribute, skipped.
COUNTRIES = {
    "France": (["France"], ["Paris"], ["euro"], ["French"], ["Europe"]),
    "Germany": (["Germany"], ["Berlin"], ["euro"], ["German"], ["Europe"]),
    "Italy": (["Italy"], ["Rome"], ["euro"], ["Italian"], ["Europe"]),
    "Spain": (["Spain"], ["Madrid"], ["euro"], ["Spanish", "Castilian"], ["Europe"]),
    "Portugal": (["Portugal"], ["Lisbon"], ["euro"], ["Portuguese"], ["Europe"]),
    "Netherlands": (["Netherlands", "the Netherlands", "Holland"], ["Amsterdam"], ["euro"], ["Dutch"], ["Europe"]),
    "Greece": (["Greece"], ["Athens"], ["euro"], ["Greek"], ["Europe"]),
    "Austria": (["Austria"], ["Vienna"], ["euro"], ["German"], ["Europe"]),
    "Sweden": (["Sweden"], ["Stockholm"], ["krona", "Swedish krona"], ["Swedish"], ["Europe"]),
    "Norway": (["Norway"], ["Oslo"], ["krone", "Norwegian krone"], ["Norwegian"], ["Europe"]),
    "Denmark": (["Denmark"], ["Copenhagen"], ["krone", "Danish krone"], ["Danish"], ["Europe"]),
    "Finland": (["Finland"], ["Helsinki"], ["euro"], ["Finnish"], ["Europe"]),
    "Poland": (["Poland"], ["Warsaw"], ["zloty", "złoty", "Polish zloty", "Polish złoty"], ["Polish"], ["Europe"]),
    "Russia": (["Russia"], ["Moscow"], ["ruble", "rouble", "Russian ruble"], ["Russian"], None),
    "England": (["England", "United Kingdom", "UK", "Britain", "Great Britain"], ["London"],
                ["pound", "pound sterling", "British pound", "sterling"], ["English"], ["Europe"]),
    "Ireland": (["Ireland"], ["Dublin"], ["euro"], None, ["Europe"]),
    "Czech Republic": (["Czech Republic", "Czechia", "Bohemia"], ["Prague"], ["koruna", "Czech koruna", "crown", "Czech crown"], ["Czech"], ["Europe"]),
    "Hungary": (["Hungary"], ["Budapest"], ["forint", "Hungarian forint"], ["Hungarian", "Magyar"], ["Europe"]),
    "Switzerland": (["Switzerland"], ["Bern", "Berne"], ["franc", "Swiss franc"], None, ["Europe"]),
    "Belgium": (["Belgium"], ["Brussels"], ["euro"], None, ["Europe"]),
    "Turkey": (["Turkey", "Türkiye"], ["Ankara"], ["lira", "Turkish lira"], ["Turkish"], None),
    "Egypt": (["Egypt"], ["Cairo"], ["pound", "Egyptian pound"], ["Arabic"], ["Africa"]),
    "Nigeria": (["Nigeria"], ["Abuja"], ["naira", "Nigerian naira"], ["English"], ["Africa"]),
    "Kenya": (["Kenya"], ["Nairobi"], ["shilling", "Kenyan shilling"], None, ["Africa"]),
    "South Africa": (["South Africa"], None, ["rand", "South African rand"], None, ["Africa"]),
    "Morocco": (["Morocco"], ["Rabat"], ["dirham", "Moroccan dirham"], ["Arabic"], ["Africa"]),
    "Ethiopia": (["Ethiopia"], ["Addis Ababa"], ["birr", "Ethiopian birr"], ["Amharic"], ["Africa"]),
    "Japan": (["Japan"], ["Tokyo"], ["yen", "Japanese yen"], ["Japanese"], ["Asia"]),
    "China": (["China"], ["Beijing", "Peking"], ["yuan", "renminbi", "Chinese yuan"], ["Chinese", "Mandarin"], ["Asia"]),
    "South Korea": (["South Korea", "Korea"], ["Seoul"], ["won", "South Korean won", "Korean won"], ["Korean"], ["Asia"]),
    "India": (["India"], ["New Delhi", "Delhi"], ["rupee", "Indian rupee"], None, ["Asia"]),
    "Thailand": (["Thailand"], ["Bangkok"], ["baht", "Thai baht"], ["Thai"], ["Asia"]),
    "Vietnam": (["Vietnam", "Viet Nam"], ["Hanoi"], ["dong", "đồng", "Vietnamese dong"], ["Vietnamese"], ["Asia"]),
    "Indonesia": (["Indonesia"], ["Jakarta"], ["rupiah", "Indonesian rupiah"], ["Indonesian", "Bahasa"], ["Asia"]),
    "Iran": (["Iran", "Persia"], ["Tehran"], ["rial", "Iranian rial"], ["Persian", "Farsi"], ["Asia"]),
    "Israel": (["Israel"], None, ["shekel", "new shekel", "Israeli shekel", "new Israeli shekel"], ["Hebrew"], ["Asia"]),
    "Saudi Arabia": (["Saudi Arabia"], ["Riyadh"], ["riyal", "Saudi riyal"], ["Arabic"], ["Asia"]),
    "Pakistan": (["Pakistan"], ["Islamabad"], ["rupee", "Pakistani rupee"], None, ["Asia"]),
    "United States": (["United States", "USA", "US", "U.S.", "America", "United States of America"],
                      ["Washington", "Washington, D.C.", "Washington D.C."], ["dollar", "US dollar", "U.S. dollar", "American dollar"],
                      ["English"], ["North America"]),
    "Canada": (["Canada"], ["Ottawa"], ["dollar", "Canadian dollar"], None, ["North America"]),
    "Mexico": (["Mexico"], ["Mexico City"], ["peso", "Mexican peso"], ["Spanish"], ["North America"]),
    "Brazil": (["Brazil"], ["Brasília", "Brasilia"], ["real", "Brazilian real"], ["Portuguese"], ["South America"]),
    "Argentina": (["Argentina"], ["Buenos Aires"], ["peso", "Argentine peso"], ["Spanish"], ["South America"]),
    "Peru": (["Peru"], ["Lima"], ["sol", "Peruvian sol", "nuevo sol"], ["Spanish"], ["South America"]),
    "Chile": (["Chile"], ["Santiago"], ["peso", "Chilean peso"], ["Spanish"], ["South America"]),
    "Colombia": (["Colombia"], ["Bogotá", "Bogota"], ["peso", "Colombian peso"], ["Spanish"], ["South America"]),
    "Australia": (["Australia"], ["Canberra"], ["dollar", "Australian dollar"], ["English"], ["Australia", "Oceania"]),
    "New Zealand": (["New Zealand"], ["Wellington"], ["dollar", "New Zealand dollar"], ["English"], ["Oceania", "Australia"]),
}

LANDMARKS = {
    "the Eiffel Tower": "France", "the Louvre": "France", "Notre-Dame Cathedral": "France",
    "the Colosseum": "Italy", "the Leaning Tower of Pisa": "Italy", "the Trevi Fountain": "Italy",
    "the Sagrada Família": "Spain", "the Alhambra": "Spain", "the Brandenburg Gate": "Germany",
    "Neuschwanstein Castle": "Germany", "the Acropolis": "Greece", "the Parthenon": "Greece",
    "Big Ben": "England", "Stonehenge": "England", "the Tower of London": "England",
    "the Kremlin": "Russia", "Red Square": "Russia", "the Taj Mahal": "India",
    "the Great Wall": "China", "the Forbidden City": "China", "Mount Fuji": "Japan",
    "the Pyramids of Giza": "Egypt", "the Sphinx": "Egypt", "the Statue of Liberty": "United States",
    "the Grand Canyon": "United States", "the Golden Gate Bridge": "United States",
    "the CN Tower": "Canada", "Christ the Redeemer": "Brazil", "Machu Picchu": "Peru",
    "Chichén Itzá": "Mexico", "the Sydney Opera House": "Australia", "Uluru": "Australia",
    "the Hagia Sophia": "Turkey", "the Atomium": "Belgium", "the Little Mermaid statue": "Denmark",
    "the Charles Bridge": "Czech Republic", "the Rijksmuseum": "Netherlands", "the Belém Tower": "Portugal",
    "Table Mountain": "South Africa", "Gyeongbokgung Palace": "South Korea", "Wat Arun": "Thailand",
    "Borobudur": "Indonesia", "Ha Long Bay": "Vietnam", "the Moai statues of Easter Island": "Chile",
    "the Cliffs of Moher": "Ireland", "Persepolis": "Iran", "the Western Wall": "Israel",
    "the Kaaba": "Saudi Arabia", "the Badshahi Mosque": "Pakistan", "the Hassan II Mosque": "Morocco",
    "the rock-hewn churches of Lalibela": "Ethiopia", "the Perito Moreno Glacier": "Argentina",
    "Milford Sound": "New Zealand", "the Hungarian Parliament Building": "Hungary",
    "Vasa Museum": "Sweden", "the Vigeland Sculpture Park": "Norway", "Suomenlinna fortress": "Finland",
    "Wawel Castle": "Poland", "Schönbrunn Palace": "Austria", "the Matterhorn's Zermatt resort": "Switzerland",
    "the Hollywood sign": "United States", "Teotihuacan": "Mexico", "the Maasai Mara reserve": "Kenya",
    "Zuma Rock": "Nigeria", "Lake Bled": None, "the Lost City of Ciudad Perdida": "Colombia",
}
CITIES = {
    "Marseille": "France", "Lyon": "France", "Munich": "Germany", "Hamburg": "Germany",
    "Milan": "Italy", "Venice": "Italy", "Naples": "Italy", "Barcelona": "Spain", "Seville": "Spain",
    "Porto": "Portugal", "Rotterdam": "Netherlands", "Salzburg": "Austria", "Gothenburg": "Sweden",
    "Bergen": "Norway", "Kraków": "Poland", "Saint Petersburg": "Russia", "Manchester": "England",
    "Liverpool": "England", "Istanbul": "Turkey", "Alexandria": "Egypt", "Lagos": "Nigeria",
    "Casablanca": "Morocco", "Osaka": "Japan", "Kyoto": "Japan", "Shanghai": "China", "Busan": "South Korea",
    "Mumbai": "India", "Kolkata": "India", "Chiang Mai": "Thailand", "Ho Chi Minh City": "Vietnam",
    "Isfahan": "Iran", "Tel Aviv": "Israel", "Jeddah": "Saudi Arabia", "Karachi": "Pakistan",
    "Chicago": "United States", "Los Angeles": "United States", "Toronto": "Canada", "Vancouver": "Canada",
    "Guadalajara": "Mexico", "Rio de Janeiro": "Brazil", "São Paulo": "Brazil", "Valparaíso": "Chile",
    "Medellín": "Colombia", "Cusco": "Peru", "Melbourne": "Australia", "Auckland": "New Zealand",
    "Zurich": "Switzerland", "Geneva": "Switzerland", "Antwerp": "Belgium", "Cork": "Ireland",
    "Cape Town": "South Africa", "Durban": "South Africa", "Mombasa": "Kenya", "Mendoza": "Argentina",
    "Rosario": "Argentina", "Thessaloniki": "Greece", "Tampere": "Finland", "Aarhus": "Denmark",
    "Brno": "Czech Republic", "Debrecen": "Hungary", "Surabaya": "Indonesia", "Marrakesh": "Morocco",
}
PEOPLE = {
    "Wolfgang Amadeus Mozart": "Austria", "Ludwig van Beethoven": "Germany", "Pablo Picasso": "Spain",
    "Salvador Dalí": "Spain", "Vincent van Gogh": "Netherlands", "Rembrandt": "Netherlands",
    "Leonardo da Vinci": "Italy", "Michelangelo": "Italy", "Galileo Galilei": "Italy",
    "Victor Hugo": "France", "Claude Monet": "France", "Mahatma Gandhi": "India", "Confucius": "China",
    "Frédéric Chopin": "Poland", "Marie Curie": "Poland", "Leo Tolstoy": "Russia",
    "Pyotr Tchaikovsky": "Russia", "William Shakespeare": "England", "Charles Darwin": "England",
    "Isaac Newton": "England", "Hans Christian Andersen": "Denmark", "Henrik Ibsen": "Norway",
    "Edvard Munch": "Norway", "Alfred Nobel": "Sweden", "Jean Sibelius": "Finland", "Frida Kahlo": "Mexico",
    "Pelé": "Brazil", "Lionel Messi": "Argentina", "Gabriel García Márquez": "Colombia",
    "Pablo Neruda": "Chile", "Nelson Mandela": "South Africa", "Akira Kurosawa": "Japan",
    "Katsushika Hokusai": "Japan", "Socrates": "Greece", "Aristotle": "Greece", "Abraham Lincoln": "United States",
    "Omar Khayyam": "Iran", "Rabindranath Tagore": "India", "Chinua Achebe": "Nigeria",
    "Cristiano Ronaldo": "Portugal", "Antonín Dvořák": "Czech Republic", "Wayne Gretzky": "Canada",
    "Albert Einstein": "Germany", "Johann Wolfgang von Goethe": "Germany", "Dante Alighieri": "Italy",
    "Miguel de Cervantes": "Spain", "Haile Gebrselassie": "Ethiopia", "Eliud Kipchoge": "Kenya",
    "Ho Chi Minh": "Vietnam", "Mao Zedong": "China", "James Joyce": "Ireland", "Franz Schubert": "Austria",
    "Sigmund Freud": None, "Fyodor Dostoevsky": "Russia", "Mark Twain": "United States",
    "Ernest Hemingway": "United States", "Jorge Luis Borges": "Argentina", "Ferenc Puskás": "Hungary",
    "Naguib Mahfouz": "Egypt", "Benazir Bhutto": "Pakistan", "Hayao Miyazaki": "Japan",
}
COMPANIES = {
    "Toyota": "Japan", "Sony": "Japan", "Nintendo": "Japan", "Honda": "Japan", "Samsung": "South Korea",
    "Hyundai": "South Korea", "LG": "South Korea", "Volkswagen": "Germany", "BMW": "Germany",
    "Siemens": "Germany", "Adidas": "Germany", "Ferrari": "Italy", "Fiat": "Italy", "Gucci": "Italy",
    "Nokia": "Finland", "IKEA": "Sweden", "Volvo": "Sweden", "Spotify": "Sweden", "Lego": "Denmark",
    "Nestlé": "Switzerland", "Rolex": "Switzerland", "Philips": "Netherlands", "Heineken": "Netherlands",
    "Zara": "Spain", "Renault": "France", "Peugeot": "France", "Chanel": "France", "Louis Vuitton": "France",
    "Rolls-Royce": "England", "Huawei": "China", "Alibaba": "China", "Tata": "India", "Coca-Cola": "United States",
    "Apple": "United States", "Microsoft": "United States", "BlackBerry": "Canada", "Embraer": "Brazil",
    "Gazprom": "Russia", "Škoda": "Czech Republic", "Guinness": "Ireland", "Infosys": "India",
    "Petrobras": "Brazil", "Aramco": "Saudi Arabia", "Equinor": "Norway", "Carlsberg": "Denmark",
    "Qantas": "Australia", "Air New Zealand": None, "Turkish Airlines": None, "Pemex": "Mexico",
}
DISHES = {
    "sushi": "Japan", "tempura": "Japan", "kimchi": "South Korea", "bibimbap": "South Korea",
    "pizza": "Italy", "tiramisu": "Italy", "risotto": "Italy", "paella": "Spain", "churros": "Spain",
    "gazpacho": "Spain", "tacos": "Mexico", "guacamole": "Mexico", "baguette": "France",
    "ratatouille": "France", "bratwurst": "Germany", "sauerkraut": "Germany", "moussaka": "Greece",
    "goulash": "Hungary", "pierogi": "Poland", "pad thai": "Thailand", "tom yum": "Thailand",
    "pho": "Vietnam", "dim sum": "China", "feijoada": "Brazil", "ceviche": "Peru", "poutine": "Canada",
    "fish and chips": "England", "Wiener schnitzel": "Austria", "fondue": "Switzerland",
    "injera": "Ethiopia", "rendang": "Indonesia", "smørrebrød": "Denmark", "tandoori chicken": "India",
    "pastel de nata": "Portugal", "stroopwafel": "Netherlands", "Vegemite": "Australia",
    "tagine": "Morocco", "borscht": None, "hamburger": None, "apple pie": None,
}
WORKS = [  # (work, role, creator aliases, creator's birth country)
    ("Hamlet", "author", ["William Shakespeare", "Shakespeare"], "England"),
    ("Don Quixote", "author", ["Miguel de Cervantes", "Cervantes"], "Spain"),
    ("War and Peace", "author", ["Leo Tolstoy", "Tolstoy"], "Russia"),
    ("Crime and Punishment", "author", ["Fyodor Dostoevsky", "Dostoevsky"], "Russia"),
    ("The Divine Comedy", "author", ["Dante Alighieri", "Dante"], "Italy"),
    ("Faust", "author", ["Johann Wolfgang von Goethe", "Goethe"], "Germany"),
    ("Les Misérables", "author", ["Victor Hugo", "Hugo"], "France"),
    ("Madame Bovary", "author", ["Gustave Flaubert", "Flaubert"], "France"),
    ("The Little Prince", "author", ["Antoine de Saint-Exupéry", "Saint-Exupéry", "Saint-Exupery"], "France"),
    ("One Hundred Years of Solitude", "author", ["Gabriel García Márquez", "García Márquez", "Gabriel Garcia Marquez"], "Colombia"),
    ("Things Fall Apart", "author", ["Chinua Achebe", "Achebe"], "Nigeria"),
    ("Gitanjali", "author", ["Rabindranath Tagore", "Tagore"], "India"),
    ("The Art of War", "author", ["Sun Tzu", "Sunzi"], "China"),
    ("The Tale of Genji", "author", ["Murasaki Shikibu", "Lady Murasaki"], "Japan"),
    ("Peer Gynt", "author", ["Henrik Ibsen", "Ibsen"], "Norway"),
    ("The Ugly Duckling", "author", ["Hans Christian Andersen", "Andersen"], "Denmark"),
    ("Pinocchio", "author", ["Carlo Collodi", "Collodi"], "Italy"),
    ("Ulysses", "author", ["James Joyce", "Joyce"], "Ireland"),
    ("The Old Man and the Sea", "author", ["Ernest Hemingway", "Hemingway"], "United States"),
    ("Pride and Prejudice", "author", ["Jane Austen", "Austen"], "England"),
    ("The Odyssey", "author", ["Homer"], "Greece"),
    ("The Republic", "author", ["Plato"], "Greece"),
    ("The Communist Manifesto", "co-author", ["Karl Marx", "Marx", "Friedrich Engels", "Engels"], "Germany"),
    ("On the Origin of Species", "author", ["Charles Darwin", "Darwin"], "England"),
    ("Mona Lisa", "painter", ["Leonardo da Vinci", "Leonardo", "da Vinci"], "Italy"),
    ("The Starry Night", "painter", ["Vincent van Gogh", "van Gogh"], "Netherlands"),
    ("Girl with a Pearl Earring", "painter", ["Johannes Vermeer", "Vermeer"], "Netherlands"),
    ("Guernica", "painter", ["Pablo Picasso", "Picasso"], "Spain"),
    ("The Persistence of Memory", "painter", ["Salvador Dalí", "Dalí", "Dali"], "Spain"),
    ("The Scream", "painter", ["Edvard Munch", "Munch"], "Norway"),
    ("Water Lilies", "painter", ["Claude Monet", "Monet"], "France"),
    ("The Great Wave off Kanagawa", "artist", ["Katsushika Hokusai", "Hokusai"], "Japan"),
    ("The Thinker", "sculptor", ["Auguste Rodin", "Rodin"], "France"),
    ("The Magic Flute", "composer", ["Wolfgang Amadeus Mozart", "Mozart"], "Austria"),
    ("the Moonlight Sonata", "composer", ["Ludwig van Beethoven", "Beethoven"], "Germany"),
    ("The Nutcracker", "composer", ["Pyotr Tchaikovsky", "Tchaikovsky", "Pyotr Ilyich Tchaikovsky"], "Russia"),
    ("The Four Seasons", "composer", ["Antonio Vivaldi", "Vivaldi"], "Italy"),
    ("Aida", "composer", ["Giuseppe Verdi", "Verdi"], "Italy"),
    ("Carmen", "composer", ["Georges Bizet", "Bizet"], "France"),
    ("Boléro", "composer", ["Maurice Ravel", "Ravel"], "France"),
    ("Finlandia", "composer", ["Jean Sibelius", "Sibelius"], None),
    ("the New World Symphony", "composer", ["Antonín Dvořák", "Dvořák", "Dvorak"], "Czech Republic"),
    ("the Minute Waltz", "composer", ["Frédéric Chopin", "Chopin"], "Poland"),
    ("Seven Samurai", "director", ["Akira Kurosawa", "Kurosawa"], "Japan"),
    ("Spirited Away", "director", ["Hayao Miyazaki", "Miyazaki"], "Japan"),
    ("the theory of general relativity", "creator", ["Albert Einstein", "Einstein"], "Germany"),
    ("the laws of motion", "formulator", ["Isaac Newton", "Newton"], "England"),
    ("dynamite", "inventor", ["Alfred Nobel", "Nobel"], "Sweden"),
    ("the World Wide Web", "inventor", ["Tim Berners-Lee", "Berners-Lee"], "England"),
    ("the phonograph", "inventor", ["Thomas Edison", "Edison"], "United States"),
]

ATTRS = {  # attribute: (single-hop template on a country, index into COUNTRIES tuple)
    "capital": ("The capital city of {} is", 1),
    "currency": ("The currency used in {} is the", 2),
    "language": ("The main language spoken in {} is", 3),
    "continent": ("{} is located on the continent of", 4),
}
SOURCES = {  # kind: (table, descriptor of the country, single-hop prompt)
    "landmark": (LANDMARKS, "the country where {} is located", "The country where {} is located is"),
    "city": (CITIES, "the country that contains the city of {}", "The country that contains the city of {} is"),
    "person": (PEOPLE, "the country where {} was born", "The country where {} was born is"),
    "company": (COMPANIES, "the country where the company {} was founded", "The country where the company {} was founded is"),
    "dish": (DISHES, "the country where the dish {} originated", "The country where the dish {} originated is"),
}


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def leaks(text: str, aliases) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(a.lower())}(?!\w)", text.lower()) for a in aliases)


def main() -> None:
    countries = sorted(COUNTRIES)
    random.Random(0).shuffle(countries)
    test_countries = set(countries[::2])
    items = []
    for kind, (table, desc, hop1) in SOURCES.items():
        for x, c in table.items():
            if c is None:
                continue
            c_alias = COUNTRIES[c][0]
            for attr, (tmpl, k) in ATTRS.items():
                ans = COUNTRIES[c][k]
                if ans is None:
                    continue
                prompt = cap(tmpl.format(desc.format(x)))
                if leaks(prompt, ans) or leaks(prompt, c_alias):
                    continue
                items.append(dict(
                    name=f"{kind}-{attr}-{re.sub(r'[^a-z0-9]+', '_', x.lower()).strip('_')}",
                    family=f"country-{kind}-{attr}", prompt=prompt, target=ans[0], aliases=ans,
                    bridge=c, bridge_aliases=c_alias,
                    hops=[[hop1.format(x), c_alias], [cap(tmpl.format(c)), ans]],
                    split="test" if c in test_countries else "train"))
    for work, role, creator, c in WORKS:
        if c is None:
            continue
        prompt = f"The country where the {role} of {work} was born is"
        c_alias = COUNTRIES[c][0]
        if leaks(prompt, c_alias) or leaks(prompt, creator):
            continue
        items.append(dict(
            name=f"work-{re.sub(r'[^a-z0-9]+', '_', work.lower()).strip('_')}", family="work-country",
            prompt=prompt, target=c, aliases=c_alias, bridge=creator[0], bridge_aliases=creator,
            hops=[[f"The {role} of {work} is", creator], [f"The country where {creator[0]} was born is", c_alias]],
            split="test" if c in test_countries else "train"))
    names = [i["name"] for i in items]
    assert len(names) == len(set(names)), "duplicate names"
    out = ROOT / "data" / "items_known.json"
    out.write_text(json.dumps(items, indent=1, ensure_ascii=False))
    by = {}
    for i in items:
        by.setdefault((i["family"].split("-")[0], i["split"]), []).append(i)
    print(f"Wrote {len(items)} items to {out}:", {k: len(v) for k, v in sorted(by.items())})


if __name__ == "__main__":
    main()
