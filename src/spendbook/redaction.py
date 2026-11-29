"""Built-in redaction of sensitive data and metadata sanitisation."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, Mapping, Optional

logger = logging.getLogger("spendbook")

MAX_METADATA_KEYS = 20
MAX_METADATA_KEY_CHARS = 64
MAX_METADATA_VALUE_CHARS = 256

# Order matters: secrets first, then cards (Luhn-checked), then phones, then emails.
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_API_KEY_RE = re.compile(
    r"\b(?:sk|pk|rk|afk)[-_][A-Za-z0-9_-]{8,}"  # OpenAI / Anthropic (sk-ant-...) / Stripe / AI Spendbook
    r"|\bAKIA[0-9A-Z]{16}\b"  # AWS access key id
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"  # GitHub tokens
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"  # Slack tokens
    r"|\bAIza[0-9A-Za-z_-]{35}"  # Google API keys
)
_CARD_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_PHONE_RE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_SECRET_KEY_RE = re.compile(
    r"pass(word|wd)?|secret|token|api[_-]?key|apikey|authorization|^auth$|credential|"
    r"private[_-]?key|cookie|session[_-]?id|access[_-]?key|signature|ssn|card[_-]?number|cvv",
    re.IGNORECASE,
)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_sub(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return "[REDACTED_CARD]"
    return match.group(0)


def _phone_sub(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    return "[REDACTED_PHONE]" if 7 <= len(digits) <= 15 else match.group(0)


def redact_text(text: str) -> str:
    """Apply the built-in redaction rules to ``text``."""
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _API_KEY_RE.sub("[REDACTED_API_KEY]", text)
    text = _CARD_RE.sub(_card_sub, text)
    text = _PHONE_RE.sub(_phone_sub, text)
    text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    return text


def apply_redaction(text: Optional[str], hook: Optional[Callable[[str], str]]) -> Optional[str]:
    """Built-in redaction followed by the user's hook. Returns None (drop content) if the hook fails."""
    if text is None:
        return None
    text = redact_text(text)
    if hook is not None:
        try:
            out = hook(text)
        except Exception:
            logger.debug("spendbook: redact hook raised; dropping captured content", exc_info=True)
            return None
        if out is None:
            return None
        text = str(out)
    return text


def looks_like_secret_key(key: str) -> bool:
    return bool(_SECRET_KEY_RE.search(key))


def looks_like_secret_value(value: str) -> bool:
    return bool(_BEARER_RE.search(value) or _API_KEY_RE.search(value))


def sanitize_metadata(
    metadata: Optional[Mapping[str, Any]],
    allowlist: Optional[frozenset] = None,
) -> Dict[str, Any]:
    """Keep only safe, small, scalar metadata.

    - keys must be strings, are truncated to 64 chars; secret-looking keys are dropped
    - values must be str/int/float/bool; strings are truncated to 256 chars
    - values that look like credentials are dropped
    - at most 20 keys (first 20 in insertion order)
    - when ``allowlist`` is set, only listed keys are kept
    """
    out: Dict[str, Any] = {}
    if not metadata:
        return out
    for key, value in metadata.items():
        if len(out) >= MAX_METADATA_KEYS:
            break
        if not isinstance(key, str) or not key:
            continue
        key = key[:MAX_METADATA_KEY_CHARS]
        if allowlist is not None and key not in allowlist:
            continue
        if looks_like_secret_key(key):
            continue
        if isinstance(value, int):  # includes bool
            out[key] = value
        elif isinstance(value, float):
            if value == value and value not in (float("inf"), float("-inf")):
                out[key] = value
        elif isinstance(value, str):
            if looks_like_secret_value(value):
                continue
            out[key] = value[:MAX_METADATA_VALUE_CHARS]
    return out
