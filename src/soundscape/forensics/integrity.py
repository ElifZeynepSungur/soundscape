"""File integrity hashes, computed on the exact bytes the user uploaded."""

from __future__ import annotations

import hashlib


def compute_hashes(data: bytes) -> dict[str, str]:
    """Return MD5, SHA-1 and SHA-256 hex digests of `data`.

    SHA-256 is the reference value; MD5 and SHA-1 are included because many
    forensic tools still report them.
    """
    return {
        "MD5": hashlib.md5(data).hexdigest(),
        "SHA-1": hashlib.sha1(data).hexdigest(),
        "SHA-256": hashlib.sha256(data).hexdigest(),
    }
