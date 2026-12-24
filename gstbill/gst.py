"""GST primitives: GSTIN check digit, amount parsing, Indian amount-in-words."""
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
STATES = {
    "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh", "19": "West Bengal",
    "24": "Gujarat", "27": "Maharashtra", "29": "Karnataka", "32": "Kerala",
    "33": "Tamil Nadu", "36": "Telangana",
}


def gstin_check_digit(first14):
    total = 0
    for i, ch in enumerate(first14):
        q, r = divmod(ALPHABET.index(ch) * (1 + i % 2), 36)
        total += q + r
    return ALPHABET[-total % 36]


def valid_gstin(value):
    s = re.sub(r"\s", "", str(value or "")).upper()
    return bool(GSTIN_RE.match(s)) and gstin_check_digit(s[:14]) == s[14]


_TO_DIGIT = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2"}
_TO_LETTER = {v: k for k, v in _TO_DIGIT.items()}


def settle_gstin(value):
    """Undo letter/digit mix-ups (O/0, I/1, S/5, B/8, Z/2) that the GSTIN format rules out.

    Positions are fixed (2 digits, 5 letters, 4 digits, 1 letter, 1 either, Z, check character), so the
    fix is forced, and it is used only when the check character confirms it. The entity code and the check
    character can each be a letter or a digit, so if another reading of those two also passes, nothing is settled.
    Otherwise returns the value as read.
    """
    s = re.sub(r"\s", "", str(value or "")).upper()
    if len(s) != 15 or valid_gstin(s):
        return value
    fixed = "".join(_TO_DIGIT.get(c, c) if i in (0, 1, 7, 8, 9, 10) else _TO_LETTER.get(c, c) if i in (2, 3, 4, 5, 6, 11, 13) else c
                    for i, c in enumerate(s))
    either = lambda c: {c, _TO_DIGIT.get(c, c), _TO_LETTER.get(c, c)}
    valid = [g for entity in either(fixed[12]) for last in either(fixed[14])
             if valid_gstin(g := fixed[:12] + entity + "Z" + last)]
    return valid[0] if len(valid) == 1 and valid[0][12] == s[12] else value


def money(value):
    """Parse a printed amount. Returns None when it is not one clean number."""
    if value is None or isinstance(value, bool):
        return None
    s = re.sub(r"(?i)rs\.?|inr|₹|/-|,|\s", "", str(value))
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def paise(value):
    return Decimal(value).quantize(Decimal("0.01"), ROUND_HALF_UP)


def fmt(value):
    """Indian digit grouping: 1234567.5 -> 12,34,567.50"""
    sign = "-" if value < 0 else ""
    whole, frac = str(paise(abs(value))).split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return sign + ",".join(groups + [tail]) + "." + frac


_ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen "
         "Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen").split()
_TENS = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def int_words(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")
    for size, name in ((10**7, "Crore"), (10**5, "Lakh"), (1000, "Thousand"), (100, "Hundred")):
        if n >= size:
            rest = n % size
            return int_words(n // size) + " " + name + (" " + int_words(rest) if rest else "")


def amount_words(value):
    rupees, p = divmod(int(paise(value) * 100), 100)
    return "Rupees " + int_words(rupees) + (f" and {int_words(p)} Paise" if p else "") + " Only"


def normal_words(text):
    drop = {"rupees", "rupee", "rs", "inr", "only", "and"}
    return [w for w in re.findall(r"[a-z]+", str(text).lower()) if w not in drop]
