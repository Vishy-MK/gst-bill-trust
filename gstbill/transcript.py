"""Third look at a document: Patram's plain transcription, where each amount keeps its printed label.

Two JSON readings can agree on a wrong field name, because both were asked the same question. The
transcription is not told which fields we want, so it does not share that mistake.
"""
import re

_AMOUNT = re.compile(r"(?<![\w.,/])-?\d[\d.,]*(?![\d.,]*\s*%)(?![\w/])")
_LETTER = re.compile(r"[^\W\d_]")


def _lines(text):
    for line in re.sub(r"```\w*", "", text or "").splitlines():
        line = re.sub(r"<[^>]*>|[*#|]", " ", line).strip()
        if line and not re.fullmatch(r"[-=:.\s]+", line):
            yield line


def amounts(text, parse):
    """[(printed label, amount)]. A label with no amount belongs to the amount on the next line."""
    out, waiting = [], ""
    for line in _lines(text):
        found = [(m, parse(m.group().rstrip(".,"))) for m in _AMOUNT.finditer(line)]
        found = [(m, v) for m, v in found if v is not None]
        label = line
        for m, _ in found:
            label = label.replace(m.group(), " ")
        if not found:
            waiting = f"{waiting} {line}".strip()
            continue
        if not _LETTER.search(re.sub(r"(?i)\b(rp|rs|inr|idr)\b", "", label)):
            label = waiting
        out += [(label.strip(), v) for _, v in found]
        waiting = ""
    return out


def name_of(label, labels):
    """The field a printed label stands for, "other" for a known different thing, None when unknown."""
    return next((field for field, pattern in labels if re.search(pattern, label, re.I)), None)


def objection(field, value, text, schema):
    """Why the transcription argues against this value, or None."""
    name = field.rsplit(".", 1)[-1]
    parse = schema.parse
    if field in {f for f, _ in schema.labels}:
        found = amounts(text, parse)
        if value is None:
            shown = [v for label, v in found if v and name_of(label, schema.labels) == field]
            return f"the transcription shows {shown[0]} here" if shown else None
        amount = parse(value)
        near = [label for label, v in found if amount is not None and abs(v) == abs(amount)]
        if not near:
            return "not in the transcription"
        if any(name_of(label, schema.labels) == field for label in near):
            return None
        return f"printed next to \"{near[-1][:40]}\""
    if value is None:
        return None
    if parse(value) is not None and name in schema.numbers:
        numbers = {abs(v) for v in (parse(m.rstrip(".,")) for m in re.findall(r"\d[\d.,]*", text)) if v is not None}
        want = abs(parse(value))
        # CGST 9% + SGST 9% is printed for a GST rate of 18.
        return None if want in numbers or (name == "gst_rate" and want / 2 in numbers) else "not in the transcription"
    plain = lambda s: re.sub(r"[\W_]", "", str(s)).lower()
    return None if plain(value) in plain(text) else "not in the transcription"
