"""Find important information in OCR text: expiry dates, amounts, phones.

Blind users shopping/cooking/handling bills need these numbers spoken
first-class, not buried in a paragraph of OCR output. Pure regex logic
over OCR blocks (dicts with 'text' or plain strings).
"""

import re

_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_EXPIRY_RE = re.compile(
    r"(?:exp|expiry|use before|best before)[^0-9]*"
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{2,4})",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"(?:₹|rs\.?)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_TOTAL_RE = re.compile(r"(?:total|balance|amount|payable)[^0-9₹]{0,12}([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b[6-9]\d{9}\b")


def _texts(blocks):
    out = []
    for b in blocks or []:
        out.append(str(b.get("text", "")) if isinstance(b, dict) else str(b))
    return out


def _dedupe(items, limit=3):
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
            if len(out) >= limit:
                break
    return out


def find_important_info(blocks):
    """Return {'expiry': [...], 'dates': [...], 'amounts': [...], 'phones': [...]}."""
    texts = _texts(blocks)
    expiry, amounts = [], []
    for text in texts:
        expiry.extend(m.group(1) for m in _EXPIRY_RE.finditer(text))
        amounts.extend("Rs " + m.group(1).replace(",", "") for m in _AMOUNT_RE.finditer(text))
        amounts.extend("Rs " + m.group(1).replace(",", "") for m in _TOTAL_RE.finditer(text)
                       if m.group(1).replace(",", "").isdigit())

    dates = [d for text in texts for d in _DATE_RE.findall(text) if d not in expiry]
    phones = []
    for text in texts:
        for match in re.finditer(r"(?<!\d)[6-9](?:[\s-]?\d){9}(?!\d)", text):
            phones.append(re.sub(r"\D", "", match.group(0)))
    return {
        "expiry": _dedupe(expiry),
        "dates": _dedupe(dates),
        "amounts": _dedupe(amounts),
        "phones": _dedupe(phones),
    }
