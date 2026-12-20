"""One quoted subject can carry over to the same speaker's next referring sentence."""
from datetime import date
import re
from cases import metadata


def enrich(texts):
    tags = metadata(texts)
    recent = {}
    for key, body in texts.items():
        parsed = re.fullmatch(r"(\d{4}-\d\d-\d\d) ([A-Z][a-z]+): (.+)", body)
        if not parsed:
            recent.clear()
            continue
        day, person, line = parsed.groups()
        when = date.fromisoformat(day)
        previous = recent.pop(person, None)
        if previous and 0 <= (when - previous[0]).days <= 3 and re.match(r"^(?:It|Its|They|Their)\b", line):
            tags[key].append(previous[1])
        quoted = re.findall(r'"([^"]*)"', line)
        if len(quoted) == 1 and re.fullmatch(r"[a-zA-Z][a-zA-Z -]{1,39}", quoted[0]):
            recent[person] = (when, quoted[0])
    return tags
