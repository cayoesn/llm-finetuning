"""Sub-quadratic MinHash LSH O(N * K) deduplication and anti-loop degeneration filter."""

from __future__ import annotations

import collections
import random
import re
import zlib
from typing import Any

_WORD_RE = re.compile(r"\b\w+\b")


class MinHashLSH:
    """Banded MinHash Locality-Sensitive Hashing for sub-quadratic O(N * K) deduplication."""

    def __init__(self, num_perm: int = 64, num_bands: int = 16, seed: int = 42) -> None:
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be evenly divisible by num_bands.")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.prime = 2_147_483_647  # 2^31 - 1

        rng = random.Random(seed)
        self.a = [rng.randint(1, self.prime - 1) for _ in range(num_perm)]
        self.b = [rng.randint(0, self.prime - 1) for _ in range(num_perm)]

        self.buckets: dict[tuple[int, tuple[int, ...]], list[int]] = collections.defaultdict(list)
        self.signatures: list[list[int]] = []

    @staticmethod
    def _tokenize(text: str) -> set[int]:
        tokens = _WORD_RE.findall(text.lower())
        return {zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF for tok in tokens}

    def compute_signature(self, text: str) -> list[int]:
        """Compute deterministic K-length MinHash signature."""
        tokens = self._tokenize(text)
        if not tokens:
            return [0] * self.num_perm

        sig: list[int] = []
        prime = self.prime
        for a_i, b_i in zip(self.a, self.b, strict=True):
            min_val = prime
            for tok in tokens:
                h = (a_i * tok + b_i) % prime
                if h < min_val:
                    min_val = h
            sig.append(min_val)
        return sig

    def is_duplicate(self, sig: list[int], threshold: float = 0.85) -> bool:
        """Check whether any candidate colliding in a band meets estimated Jaccard >= threshold."""
        candidates: set[int] = set()
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            band_key = (band_idx, tuple(sig[start : start + self.rows_per_band]))
            for idx in self.buckets.get(band_key, ()):
                candidates.add(idx)

        for cand_idx in candidates:
            cand_sig = self.signatures[cand_idx]
            matches = sum(1 for x, y in zip(sig, cand_sig, strict=True) if x == y)
            if (matches / self.num_perm) >= threshold:
                return True
        return False

    def insert(self, sig: list[int], idx: int) -> None:
        """Insert a signature into all LSH band buckets."""
        self.signatures.append(sig)
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            band_key = (band_idx, tuple(sig[start : start + self.rows_per_band]))
            self.buckets[band_key].append(idx)


def detect_repetitive_loop(text: str, max_consecutive_repeats: int = 3) -> bool:
    """Detect consecutive n-gram repetition loops (1 <= L <= 8 words) in O(|T|)."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < 6:
        return False

    for chunk_len in range(1, 9):
        consecutive = 1
        for i in range(chunk_len, len(words) - chunk_len + 1, chunk_len):
            if words[i - chunk_len : i] == words[i : i + chunk_len]:
                consecutive += 1
                if consecutive >= max_consecutive_repeats:
                    return True
            else:
                consecutive = 1
    return False


def curate_sft_records(
    records: list[dict[str, Any]],
    similarity_threshold: float = 0.85,
    min_assistant_chars: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply length filtering, anti-loop filtering, and MinHash LSH deduplication."""
    lsh = MinHashLSH(num_perm=64, num_bands=16, seed=seed)
    cleaned: list[dict[str, Any]] = []
    stats = {
        "input_count": len(records),
        "short_removed": 0,
        "loops_removed": 0,
        "duplicates_removed": 0,
        "output_count": 0,
    }

    for rec in records:
        messages = rec.get("messages", [])
        user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
        assistant_texts = [m["content"] for m in messages if m["role"] == "assistant"]

        if not assistant_texts or any(len(t.strip()) < min_assistant_chars for t in assistant_texts):
            stats["short_removed"] += 1
            continue

        if any(detect_repetitive_loop(t) for t in assistant_texts):
            stats["loops_removed"] += 1
            continue

        sig = lsh.compute_signature(user_text)
        if lsh.is_duplicate(sig, threshold=similarity_threshold):
            stats["duplicates_removed"] += 1
            continue

        lsh.insert(sig, len(cleaned))
        cleaned.append(rec)

    stats["output_count"] = len(cleaned)
    return cleaned, stats
