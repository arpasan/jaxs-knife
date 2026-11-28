"""Format normalization for interval text. Presentation is not science."""

from __future__ import annotations

import re
import unicodedata

_MATH_DOLLAR = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$")
_MATH_PAREN = re.compile(r"\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]")
_TEXT_WRAP = re.compile(r"\\(?:text|mathrm|operatorname)\{([^{}]*)\}")
_EMPH = re.compile(r"(\*\*|__|\*|_|`)")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def normalize_text(text: str) -> str:
    """Fold LaTeX, Unicode, and markdown wrappers to plain interval text.

    Parameters
    ----------
    text : str
        Report or JSON string.

    Returns
    -------
    str
        Normalized text. The original is not modified.
    """
    raw = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH)
    raw = raw.replace("\\%", "%").replace("\\,", " ").replace("\\ ", " ")
    raw = _TEXT_WRAP.sub(r"\1", raw)

    def _unwrap(match: re.Match[str]) -> str:
        body = match.group(0)
        body = body.replace("$$", "").replace("$", "")
        body = body.replace("\\(", "").replace("\\)", "")
        body = body.replace("\\[", "").replace("\\]", "")
        return body

    raw = _MATH_DOLLAR.sub(_unwrap, raw)
    raw = _MATH_PAREN.sub(_unwrap, raw)
    raw = _EMPH.sub("", raw)
    raw = raw.replace("|", " ")
    raw = re.sub(r"\s+", " ", raw)
    raw = re.sub(r"\bper\s+cent\b", "%", raw, flags=re.I)
    raw = re.sub(r"\bpercent\b", "%", raw, flags=re.I)
    raw = re.sub(r"\b(\d+(?:\.\d+)?)\s*-\s*%", r"\1%", raw)
    raw = re.sub(
        r"\bhighest(?:\s+posterior)?\s+density\b|\bhpd\b|\bshortest\b",
        "hdi",
        raw,
        flags=re.I,
    )
    raw = re.sub(
        r"\bequal[-\s]?tailed\b|\bcentral\b|\bquantile interval\b|\beti\b",
        "eti",
        raw,
        flags=re.I,
    )
    raw = re.sub(r"r\s*̂|\\hat\{\s*r\s*\}|\br[\s_]?hat\b|\bsplit-rhat\b", "rhat", raw, flags=re.I)
    return raw


def has_nominal_percents(text: str) -> bool:
    """True when both 50% and 94% survive normalization."""
    norm = normalize_text(text)
    has_50 = re.search(r"\b50\s*%", norm) is not None
    has_94 = re.search(r"\b94\s*%", norm) is not None
    return has_50 and has_94


_ENDPOINT = re.compile(
    r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:to|,|–|—)\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
    re.I,
)


def extract_endpoint_pairs(text: str) -> list[tuple[float, float]]:
    """Return numeric endpoint pairs from normalized text.

    Parameters
    ----------
    text : str
        Report text.

    Returns
    -------
    list[tuple[float, float]]
        ``(lo, hi)`` pairs in reading order.
    """
    norm = normalize_text(text)
    pairs: list[tuple[float, float]] = []
    for match in _ENDPOINT.finditer(norm):
        lo = float(match.group(1))
        hi = float(match.group(2))
        if hi < lo:
            lo, hi = hi, lo
        pairs.append((lo, hi))
    return pairs
