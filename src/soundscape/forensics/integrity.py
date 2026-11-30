"""Dosya bütünlüğü özetleri; kullanıcının yüklediği baytların kendisi üzerinden hesaplanır."""

from __future__ import annotations

import hashlib


def compute_hashes(data: bytes) -> dict[str, str]:
    """`data` için MD5, SHA-1 ve SHA-256 özet değerlerini (hex) döndürür.

    Referans değer SHA-256'dır. MD5 ve SHA-1, birçok adli bilişim aracı hâlâ
    bunları raporladığı için karşılaştırma amacıyla eklenmiştir.
    """
    return {
        "MD5": hashlib.md5(data).hexdigest(),
        "SHA-1": hashlib.sha1(data).hexdigest(),
        "SHA-256": hashlib.sha256(data).hexdigest(),
    }
