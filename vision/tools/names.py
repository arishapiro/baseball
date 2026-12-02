"""Players' names are kept out of the repo: captions are stored with a code per player ("P07 walks").

The list of names and codes is data/private/names.csv (not committed), so it stays on this machine;
lowercase_too=no there for a name that is also a word (replaced only when capitalized). A caption's
player the list doesn't know yet (the first word, as parse_captions reads it) gets the next free
code. A name only ever mentioned mid-sentence isn't caught until it starts a caption.
"""
import csv
import os
import re

PRIVATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "private", "names.csv")
CODE = re.compile(r"^P\d\d+$")


def load():
    """{name: (code, also replace the lowercase form)}"""
    if not os.path.exists(PRIVATE):
        return {}
    with open(PRIVATE, newline="") as f:
        return {r["name"]: (r["code"], r.get("lowercase_too", "yes") != "no") for r in csv.DictReader(f)}


def register(name, names):
    """The code for a player's name, adding a new one to the private list if needed."""
    name = name.strip(" ,.")
    if not name or CODE.match(name):
        return name
    if name not in names:
        used = {int(c[1:]) for c, _ in names.values()}
        names[name] = (f"P{next(i for i in range(1, len(used) + 2) if i not in used):02d}", True)
        os.makedirs(os.path.dirname(PRIVATE), exist_ok=True)
        with open(PRIVATE, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "code", "lowercase_too"])
            w.writerows([n, c, "yes" if low else "no"] for n, (c, low) in names.items())
    return names[name][0]


def anonymize(text, names):
    for name in sorted(names, key=len, reverse=True):
        code, low = names[name]
        forms = [name, name.lower()] if low else [name]
        text = re.sub(r"\b(?:%s)\b" % "|".join(map(re.escape, forms)), code, text)
    return text


def anonymize_captions(texts):
    """Each caption with its player registered and every known name replaced by its code."""
    from parse_captions import parse
    names = load()
    for t in texts:
        player = parse(anonymize(t, names))["player"] if t else None
        if player:
            register(player, names)
    return [anonymize(t, names) for t in texts]
