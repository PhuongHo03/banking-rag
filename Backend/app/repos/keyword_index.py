"""BM25 keyword index kept in process memory.

The previous keyword branch tokenised every chunk again for every question and
ranked by the share of overlapping words. This index tokenises each chunk once,
keeps an inverted index, and ranks by BM25 (k1=1.2, b=0.75), so common words
count less and only chunks sharing a word with the question are scored.
"""

from __future__ import annotations

import math
import re
from array import array
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.IGNORECASE)
_TITLE_FIELDS = ("title", "original_filename", "storage_key", "source_uri")
# Rows ranked before the rest is sorted. Business filters rarely reject this many.
_FIRST_BLOCK = 1024


def tokenize(value: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(value)]


def terms(value: str) -> list[str]:
    """Single syllables plus neighbouring pairs.

    Most Vietnamese words are written as two syllables, so the pair "lãi suất"
    says far more than "lãi" and "suất" found apart.
    """

    tokens = tokenize(value)
    return tokens + [f"{first} {second}" for first, second in zip(tokens, tokens[1:], strict=False)]


class KeywordIndex:
    """Immutable BM25 index over repository rows."""

    def __init__(self, rows: list[dict[str, Any]], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.rows = rows
        total = len(rows)
        # One entry per (chunk, word) in three flat arrays. A Counter per chunk
        # needed gigabytes for a corpus of 60,000 chunks.
        self._vocabulary: dict[str, int] = {}
        word_ids, positions, frequencies = array("i"), array("i"), array("i")
        lengths = np.zeros(total)
        for position, row in enumerate(rows):
            metadata = row.get("metadata") or {}
            title = " ".join(str(metadata.get(field) or "") for field in _TITLE_FIELDS)
            tokens = terms(f"{title} {row.get('content', '')}")
            lengths[position] = len(tokens)
            counted = Counter(tokens)
            word_ids.extend(
                self._vocabulary.setdefault(token, len(self._vocabulary)) for token in counted
            )
            positions.extend([position] * len(counted))
            frequencies.extend(counted.values())

        # Equal scores are ordered by chunk id, so the same question always
        # returns the same rows.
        by_id = sorted(range(total), key=lambda p: str(rows[p].get("chunk_id", "")))
        self._tie_break = np.empty(total, dtype=np.int64)
        self._tie_break[by_id] = np.arange(total)

        # Group the entries by word: word w owns the slice starts[w]:starts[w + 1].
        words = np.array(word_ids, dtype=np.intc)
        order = np.argsort(words, kind="stable")
        words = words[order]
        self._positions = np.array(positions, dtype=np.intc)[order]
        frequency = np.array(frequencies, dtype=np.float64)[order]
        document_frequency = np.bincount(words, minlength=len(self._vocabulary))
        self._starts = np.concatenate(([0], np.cumsum(document_frequency)))

        average = float(lengths.mean()) if total else 0.0
        norm = k1 * (1 - b + b * (lengths / average if average else lengths))
        idf = np.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
        self._weights = idf[words] * frequency * (k1 + 1) / (frequency + norm[self._positions])
        # Highest weight one occurrence of each word could ever reach. It turns
        # raw BM25 sums into a 0..1 share, because downstream stages compare
        # keyword scores with cosine similarities.
        self._ceiling = idf * (k1 + 1)
        self._unseen_ceiling = math.log(1 + (total + 0.5) / 0.5) * (k1 + 1)

    def search(
        self,
        query: str,
        limit: int,
        accept: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        """Return the best rows as (score between 0 and 1, row), best first."""

        if limit <= 0:
            return []
        scores = np.zeros(len(self.rows))
        ideal = 0.0
        for token in terms(query):
            word = self._vocabulary.get(token)
            if word is None:
                ideal += self._unseen_ceiling
                continue
            ideal += float(self._ceiling[word])
            entries = slice(self._starts[word], self._starts[word + 1])
            scores[self._positions[entries]] += self._weights[entries]

        accepted: list[tuple[float, dict[str, Any]]] = []
        # Business filters are tested only while walking down the ranking,
        # instead of filtering the whole corpus first.
        for position in self._ranked(scores, limit):
            row = self.rows[position]
            if accept is None or accept(row):
                accepted.append((float(scores[position]) / ideal, row))
                if len(accepted) == limit:
                    break
        return accepted

    def _ranked(self, scores: np.ndarray, limit: int) -> Iterator[int]:
        """Positions with a score, best first. Sorts the whole list only when asked for it."""

        matched = np.flatnonzero(scores)
        first = max(_FIRST_BLOCK, 2 * limit)
        done = 0
        if len(matched) > 2 * first:
            cut = np.partition(scores[matched], len(matched) - first)[len(matched) - first]
            head = self._sorted(matched[scores[matched] >= cut], scores)
            yield from head
            done = len(head)
        yield from self._sorted(matched, scores)[done:]

    def _sorted(self, positions: np.ndarray, scores: np.ndarray) -> list[int]:
        return positions[np.lexsort((self._tie_break[positions], -scores[positions]))].tolist()
