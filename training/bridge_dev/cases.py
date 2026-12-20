"""Fictional, English development fixtures. Never use these for independent acceptance."""
import re

# Each store is an independent community. A nickname is intentionally reused across stores.
SCENES = [
    ("Mira", "Lark", "Nico", "Sage", "pottery class", "copper kiln", "ceramic bowls",
     "orchard studio", "stone barn", "freight lift", "red lantern", "handcart", "padded crates"),
    ("Owen", "Lark", "Rita", "Wren", "puppet show", "velvet stage", "painted masks",
     "chapel annex", "mill theater", "garden entrance", "blue pennant", "cargo bike", "fabric sleeves"),
    ("Vera", "Ash", "Dale", "Pip", "garden club", "cedar nursery", "tomato seedlings",
     "river meadow", "hill allotment", "canal gate", "silver arch", "wheelbarrow", "bamboo trays"),
    ("Hugo", "Jet", "Sara", "Ash", "choir rehearsal", "granite auditorium", "sheet music",
     "library hall", "station loft", "service stairs", "yellow banner", "wooden trolley", "canvas folders"),
]


def metadata(texts):
    """Resolve only earlier, explicit first-person nicknames of the speaker in this store."""
    speakers = {}
    owners = {}
    out = {}
    for key, body in texts.items():
        match = re.fullmatch(r"\d{4}-\d\d-\d\d ([A-Z][a-z]+): (.+)", body)
        out[key] = []
        if not match:
            continue
        speaker, line = match.groups()
        alias = re.fullmatch(r"(?:My nickname is|I go by) ([A-Z][a-z]+)\.", line)
        if alias:
            name = alias[1]
            owners.setdefault(name, set()).add(speaker)
            speakers[speaker] = name
        elif (name := speakers.get(speaker)) and owners[name] == {speaker} and name != speaker:
            out[key] = [name]
    return out


def build(scene):
    a, nick, b, other, event, place, item, old, new, door, marker, vehicle, cover = scene
    lines = [
        (a, f"My nickname is {nick}."),
        (b, f"I go by {other}."),
        (a, f"I booked the {old} for our weekly {event}."),
        (b, f"I ordered the {item} for the weekend fair."),
        (a, f"The {item} are fragile. I store mine in {cover}."),
        (b, f"I use a delivery van to move my supplies to the {old}."),
        (a, f"My supplier for the {item} is the {place}."),
        ("Alex", f"The {place} accepts deliveries only at the {door}."),
        ("Alex", f"Look for the {marker} above the {door}."),
        (a, f"For transport I put all my supplies on a {vehicle}."),
        (b, f"I keep my {item} inside plain cardboard boxes."),
        (b, f"The new location for my weekend fair is the {new}."),
        (a, f"I moved our weekly {event} to the {new}. The old booking is cancelled."),
        ("Alex", f"The {new} has no heating, so visitors need coats."),
        (b, "I paid the annual membership fee by bank transfer."),
        (a, "My younger brother collects antique clocks."),
        ("Jan", f"The {old} still hosts a weekly craft market."),
        ("Jan", f"The {event} poster is printed on recycled paper."),
    ]
    for person, site, access, product in [
        ("Elsa", "harbor depot", "rear ramp", "textiles"),
        ("Otis", "market arcade", "north door", "prints"),
        ("Anya", "birch workshop", "courtyard", "furniture"),
        ("Luis", "plaza warehouse", "south gate", "lamps"),
        ("Cleo", "marina office", "basement", "tools"),
        ("Yuri", "corner shop", "side entrance", "gifts"),
    ]:
        lines.extend([(person, f"My supplier for {product} is the {site}."),
                      ("Alex", f"All deliveries for the {site} use the {access}.")])
    texts = {f"R{i:03}": f"2025-05-{i:02} {who}: {line}" for i, (who, line) in enumerate(lines, 1)}
    questions = [
        ("alias", f"Which supplier did {nick} choose?", [7]),
        ("alias", f"What does {nick} store the {item} in?", [5]),
        ("alias", f"How does {other} pay the annual membership fee?", [15]),
        ("alias", f"What does {nick}'s younger brother collect?", [16]),
        ("bridge", f"Which delivery entrance does the supplier of the {item} require?", [7, 8]),
        ("bridge", f"How can I recognize the entrance for deliveries to the {place}?", [8, 9]),
        ("bridge", f"Why should people bring warm clothes to the new location of the {event}?", [13, 14]),
        ("update", f"Where was the weekly {event} held before and where is it now?", [3, 13]),
        ("update", f"Which venue did {nick} originally book for the {event}, and where did it move?", [3, 13]),
        ("direct", f"How does {a} transport supplies?", [10]),
        ("empty", f"How much did {nick} pay to book the {old}?", []),
        ("empty", f"Where does {other}'s younger brother live?", []),
        ("empty", f"Who repaired the heating at the {new}?", []),
    ]
    return texts, [dict(kind=k, q=q, refs=[f"R{i:03}" for i in ids]) for k, q, ids in questions]
