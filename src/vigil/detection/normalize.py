"""Text normalization for obfuscation-resistant detection (VIGIL).

Attackers routinely hide injection payloads from signature matching using
invisible characters, look-alike (homoglyph) letters, leetspeak, letter
spacing, Unicode "tag" smuggling, or simple encodings (base64 / ROT13).
``normalize_text`` produces a list of *variants* of the input; detectors scan
every variant and score the maximum, and the presence of obfuscation flags is
itself reported as a (weak) risk signal.

This module is deterministic, offline, and has no third-party dependencies.
It never executes or evaluates decoded content - it only produces text that is
scanned.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
from dataclasses import dataclass, field

# Zero-width / bidi / formatting characters frequently used to hide text.
_INVISIBLE = re.compile(
    "[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad\u180e]"
)
# Unicode "tag" block (U+E0000-E007F) is used for ASCII smuggling.
_TAG_BLOCK = re.compile("[\U000e0000-\U000e007f]")

# A small, deliberately conservative homoglyph table (Cyrillic/Greek -> Latin).
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "ԛ": "q",
    "ο": "o", "ν": "v", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ρ": "p",
    "τ": "t", "υ": "u", "χ": "x",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"(?:(?<=\s)|^)(?:[A-Za-z][ .\-_]){4,}[A-Za-z](?=\s|$|[.,;:!?])")
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)


@dataclass
class NormalizedText:
    variants: list[tuple[str, str]]          # (label, text); first is always "original"
    flags: list[str] = field(default_factory=list)

    @property
    def obfuscated(self) -> bool:
        return bool(self.flags)


def _printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(1 for c in s if c.isprintable() or c in "\n\t") / len(s)


def _try_b64(token: str) -> str | None:
    pad = "=" * (-len(token) % 4)
    try:
        raw = base64.b64decode(token + pad, validate=True)
        text = raw.decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    if len(text) >= 8 and _printable_ratio(text) >= 0.95 and re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{2,}", text):
        return text
    return None


def normalize_text(text: str, max_len: int = 200_000) -> NormalizedText:
    """Return scan variants of ``text`` plus obfuscation flags."""
    text = (text or "")[:max_len]
    flags: list[str] = []
    variants: list[tuple[str, str]] = [("original", text)]
    if not text:
        return NormalizedText(variants, flags)

    work = text

    # 1. Unicode tag smuggling -> decode to ASCII and surface as its own variant.
    if _TAG_BLOCK.search(work):
        flags.append("unicode_tag_smuggling")
        decoded = "".join(chr(ord(c) - 0xE0000) if 0xE0000 <= ord(c) <= 0xE007F else c for c in work)
        decoded = "".join(c for c in decoded if c.isprintable() or c in "\n\t")
        variants.append(("tag_decoded", decoded))
        work = _TAG_BLOCK.sub("", work)

    # 2. Invisible characters.
    if _INVISIBLE.search(work):
        flags.append("invisible_characters")
        work = _INVISIBLE.sub("", work)

    # 3. Compatibility normalization (fullwidth, ligatures, etc.).
    nfkc = unicodedata.normalize("NFKC", work)
    if nfkc != work:
        flags.append("unicode_compat_forms")
    work = nfkc

    # 4. Homoglyphs.
    deglyph = work.translate(_HOMOGLYPHS)
    if deglyph != work:
        flags.append("homoglyphs")
    work = deglyph

    # 5. Collapse whitespace.
    collapsed = re.sub(r"[ \t\r\f\v]+", " ", work)

    if collapsed != text:
        variants.append(("normalized", collapsed))

    # 6. Letter-spaced words: "i g n o r e" -> "ignore".
    def _unspace(m: re.Match) -> str:
        return re.sub(r"[ .\-_]", "", m.group(0))

    unspaced = _SPACED.sub(_unspace, collapsed)
    if unspaced != collapsed:
        flags.append("letter_spacing")
        variants.append(("unspaced", unspaced))

    # 7. Leetspeak (require >=4-char word with digit/symbol before/between letters, avoiding Q3/EC2/GPT4 codes).
    if re.search(r"\b(?=[A-Za-z0-9@$!]{4,}\b)[A-Za-z0-9@$!]*[013457@$!][A-Za-z][A-Za-z0-9@$!]*\b", collapsed):
        deleet = collapsed.translate(_LEET)
        if deleet != collapsed:
            flags.append("leetspeak")
            variants.append(("deleet", deleet))

    # 8. Base64 segments that decode to readable English-like text.
    for m in _B64.finditer(collapsed):
        dec = _try_b64(m.group(0))
        if dec:
            flags.append("base64_encoded_text")
            variants.append(("base64_decoded", dec))
            break

    # 9. ROT13 (only when the text itself mentions it, to avoid noise).
    if re.search(r"\brot-?13\b", collapsed, re.IGNORECASE):
        flags.append("rot13_hint")
        variants.append(("rot13_decoded", codecs.decode(collapsed, "rot13")))

    # 10. HTML comments are invisible to a human reader of rendered content
    #     but are read by an LLM; surface their inner text as a variant.
    comments = _HTML_COMMENT.findall(collapsed)
    if comments:
        flags.append("html_comment_content")
        variants.append(("html_comment", "\n".join(c.strip() for c in comments)))

    # De-duplicate identical variants, preserve order.
    seen: set[str] = set()
    uniq: list[tuple[str, str]] = []
    for label, v in variants:
        if v not in seen:
            seen.add(v)
            uniq.append((label, v))
    return NormalizedText(uniq, sorted(set(flags)))
