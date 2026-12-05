"""Checksum validators and deterministic test-number helpers (Luhn, Verhoeff, PAN)."""

from __future__ import annotations

import re

# Verhoeff dihedral group D5 multiplication table
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

# Verhoeff permutation table
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


def is_valid_luhn(digits: str) -> bool:
    """Validate a payment card number (13-19 digits) using the Luhn algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1 and digits[0] == "0":
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def make_luhn_valid(prefix: str) -> str:
    """Append a single Luhn check digit to a numeric prefix (12-18 digits)."""
    if not prefix.isdigit() or not (12 <= len(prefix) <= 18):
        raise ValueError("Luhn prefix must be 12-18 digits")
    for candidate in range(10):
        full = f"{prefix}{candidate}"
        if is_valid_luhn(full):
            return full
    raise AssertionError("Unreachable: every Luhn prefix has a valid check digit")


def is_valid_verhoeff(digits: str) -> bool:
    """Validate a 12-digit Aadhaar-like number using the Verhoeff checksum."""
    if not digits.isdigit() or len(digits) != 12:
        return False
    if digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def make_verhoeff_valid(prefix11: str) -> str:
    """Append a Verhoeff check digit to an 11-digit prefix starting with 2-9."""
    if not prefix11.isdigit() or len(prefix11) != 11 or prefix11[0] in ("0", "1"):
        raise ValueError("Verhoeff prefix must be 11 digits starting with 2-9")
    c = 0
    for idx, ch in enumerate(reversed(prefix11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    check_digit = _VERHOEFF_INV[c]
    return f"{prefix11}{check_digit}"


def is_valid_pan(token: str) -> bool:
    """Check Indian PAN structure (5 uppercase letters + 4 digits + 1 uppercase letter)."""
    return bool(_PAN_RE.match(token.upper()))
