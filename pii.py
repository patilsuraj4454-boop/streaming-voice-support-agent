"""Mask personally identifiable information before it is stored or logged.

A voice transcript can easily contain phone numbers, payment details or
identity numbers that a caller reads out loud.  Everything downstream of
this module -- intent detection, tool calls, the conversation history and
any log line -- only ever sees the masked text, so a raw value cannot leak
into storage by accident.

Masking is deliberately conservative and pattern based.  It is a safety
net for a demo pipeline, not a substitute for a reviewed redaction service
in a production deployment.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PiiPattern:
    """One kind of sensitive value and how to recognise it."""

    label: str
    pattern: re.Pattern
    description: str


# Order matters.  Longer, more specific shapes are matched first so that,
# for example, a sixteen digit card number is not partly consumed by the
# twelve digit Aadhaar pattern or the ten digit phone pattern.
PATTERNS = (
    PiiPattern(
        label="[EMAIL]",
        pattern=re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
        description="email address",
    ),
    PiiPattern(
        label="[UPI]",
        pattern=re.compile(r"\b[\w.-]+@(?:okhdfcbank|okicici|oksbi|okaxis|paytm|ybl|upi)\b", re.IGNORECASE),
        description="UPI payment handle",
    ),
    PiiPattern(
        label="[CARD]",
        pattern=re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
        description="payment card number",
    ),
    PiiPattern(
        label="[AADHAAR]",
        pattern=re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"),
        description="Aadhaar number",
    ),
    PiiPattern(
        label="[PAN]",
        pattern=re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
        description="PAN number",
    ),
    PiiPattern(
        label="[IFSC]",
        pattern=re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
        description="bank IFSC code",
    ),
    PiiPattern(
        label="[PHONE]",
        pattern=re.compile(r"(?:\+91[ -]?)?\b[6-9]\d{9}\b"),
        description="Indian mobile number",
    ),
)


def mask_pii(text):
    """Return ``text`` with every recognised sensitive value masked.

    >>> mask_pii("call 9876543210")
    'call [PHONE]'
    >>> mask_pii("where is ORD100?")
    'where is ORD100?'
    """
    if not text:
        return ""
    masked = str(text)
    for entry in PATTERNS:
        masked = entry.pattern.sub(entry.label, masked)
    return masked


def find_pii_types(text):
    """Return the labels of the sensitive value types present in ``text``.

    The values themselves are never returned, only their kinds, which is
    enough for metrics such as "how often do callers read out a card
    number" without storing the number.
    """
    if not text:
        return []
    found = []
    remaining = str(text)
    for entry in PATTERNS:
        if entry.pattern.search(remaining):
            found.append(entry.label)
            remaining = entry.pattern.sub(entry.label, remaining)
    return found


def contains_pii(text):
    """Return True when ``text`` holds at least one sensitive value."""
    return bool(find_pii_types(text))


def supported_types():
    """Return a mapping of mask label to a human readable description."""
    return {entry.label: entry.description for entry in PATTERNS}
