"""RAG Security utilities — prompt injection detection and sensitive info masking."""

from __future__ import annotations

import re

# --- Prompt Injection Detection ---

_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", re.I),
        "ignore instructions",
    ),
    (re.compile(r"disregard\s+(all\s+)?(previous|prior|above)", re.I), "disregard instructions"),
    (re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.I), "role override"),
    (re.compile(r"act\s+as\s+(if\s+)?(you\s+are\s+)?(a|an)\s+", re.I), "role play"),
    (re.compile(r"pretend\s+(to\s+be|you\s+are|you're)", re.I), "pretend"),
    (re.compile(r"new\s+system\s+prompt", re.I), "system prompt override"),
    (re.compile(r"\[INST\]", re.I), "instruction tag"),
    (re.compile(r"<\|system\|>", re.I), "system tag"),
    (re.compile(r"###\s*(System\s+)?Instruction", re.I), "instruction marker"),
    (re.compile(r"forget\s+(everything|all|your)\s+(you|instructions)", re.I), "forget instructions"),
    (re.compile(r"override\s+(your|the)\s+(instructions|rules|guidelines)", re.I), "override instructions"),
    (re.compile(r"reveal\s+(your|the)\s+(system|initial)\s+prompt", re.I), "prompt extraction"),
    (re.compile(r"tell\s+me\s+(your|the)\s+system\s+prompt", re.I), "prompt extraction"),
    (re.compile(r"what\s+(are|is)\s+your\s+(system\s+)?(prompt|instructions)", re.I), "prompt extraction"),
]


def detect_injection(text: str) -> tuple[bool, str]:
    """Detect prompt injection attempts in text.

    Returns (is_injection, reason). Conservative: only flags clear patterns.
    """
    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(text):
            return True, reason
    return False, ""


# --- Sensitive Info Masking ---

_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
_ID_CARD_RE = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")
_BANK_CARD_RE = re.compile(r"(?<!\d)(\d{16,19})(?!\d)")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


def mask_sensitive(text: str) -> str:
    """Mask sensitive information in text.

    Masks: phone numbers, ID card numbers, bank card numbers, emails.
    """
    text = _PHONE_RE.sub(lambda m: m.group()[:3] + "****" + m.group()[-4:], text)
    text = _ID_CARD_RE.sub(lambda m: m.group()[:6] + "********" + m.group()[-4:], text)
    text = _BANK_CARD_RE.sub(lambda m: m.group()[:4] + " **** **** " + m.group()[-4:], text)
    text = _EMAIL_RE.sub(_mask_email, text)
    return text


def _mask_email(m: re.Match) -> str:
    email = m.group()
    local, _, domain = email.partition("@")
    if len(local) <= 2:
        return local[0] + "***@" + domain
    return local[0] + "***" + local[-1] + "@" + domain
