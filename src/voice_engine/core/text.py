"""Tag-aware sentence chunking and text normalization for streaming TTS."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

log = logging.getLogger("voice_engine.core.text")

__all__ = [
    "CJK_CPS",
    "Chunk",
    "DEFAULT_CPS",
    "LANG_RULES",
    "LEGACY_TAGS",
    "OFFICIAL_TAGS",
    "LangRules",
    "RECOMMENDED_TAGS",
    "StreamingChunker",
    "TAG_SEC",
    "estimate_sec",
    "is_cjk",
    "split_text",
]

# Character per second estimates
CJK_CPS: float = 4.5
DEFAULT_CPS: float = 14.0
TAG_SEC: float = 0.4

# Regular expressions
TAG_RE = re.compile(r"\[([a-zA-Z0-9_\-]+)\]")
STYLE_START_RE = re.compile(r"^\s*\(([^\)]*)\)\s*")
NUMBER_PROTECT_RE = re.compile(r"\b\d+([.,٫/:]\d+)+\b")

# Official VoxCPM2 non-verbal tags (spelling and casing as documented in the VoxCPM cookbook,
# https://voxcpm.readthedocs.io/en/latest/cookbook.html). Input text must use these exact names;
# only letter case is normalized, names are never remapped to other tags.
OFFICIAL_TAGS: frozenset[str] = frozenset(
    {
        "laughing",
        "sigh",
        "Uhm",
        "Shh",
        "Question-ah",
        "Question-ei",
        "Question-en",
        "Question-oh",
        "Surprise-wa",
        "Surprise-yo",
        "Dissatisfaction-hnn",
    }
)

# Tags kept from earlier versions of this project. They are not in the official VoxCPM2 table,
# so their effect is unverified; they are passed through to the model as-is.
LEGACY_TAGS: frozenset[str] = frozenset(
    {
        "gasp",
        "pant",
        "groan",
        "snicker",
        "cough",
        "yawn",
        "giggle",
        "clear-throat",
        "screaming",
        "whispering",
        "crying",
    }
)

RECOMMENDED_TAGS: frozenset[str] = OFFICIAL_TAGS | LEGACY_TAGS

# Case-insensitive lookup returning the canonical spelling, e.g. "uhm" -> "Uhm".
_TAG_CANONICAL: dict[str, str] = {tag.lower(): tag for tag in RECOMMENDED_TAGS}

# Standard abbreviations
VI_ABBR: frozenset[str] = frozenset(
    {
        "TP.",
        "Q.",
        "P.",
        "v.v.",
        "PGS.",
        "TS.",
        "ThS.",
        "BS.",
        "DS.",
        "GS.",
        "KTS.",
        "CN.",
        "Th.S.",
        "P.GS.",
    }
)
EN_ABBR: frozenset[str] = frozenset(
    {
        "Mr.",
        "Mrs.",
        "Ms.",
        "Dr.",
        "Prof.",
        "Sr.",
        "Jr.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "St.",
        "Ave.",
        "Gen.",
        "Col.",
    }
)
ES_ABBR: frozenset[str] = frozenset({"Sr.", "Sra.", "Srta.", "Dr.", "Dra.", "etc.", "Prof."})
FR_ABBR: frozenset[str] = frozenset({"M.", "Mme.", "Mlle.", "Dr.", "Prof.", "etc."})
PT_ABBR: frozenset[str] = frozenset({"Sr.", "Sra.", "Dr.", "Dra.", "etc.", "Prof."})
AR_ABBR: frozenset[str] = frozenset()
HI_ABBR: frozenset[str] = frozenset()
ZH_ABBR: frozenset[str] = frozenset()


@dataclass
class Chunk:
    """Represents a speech segment ready for synthesis."""

    text: str
    style: str | None
    boundary_type: Literal["soft", "sentence", "paragraph", "end"]


@dataclass(frozen=True)
class LangRules:
    """Punctuation and segmentation rules for a specific language."""

    terminals: str
    immediate: str
    soft: str
    abbreviations: frozenset[str]


LANG_RULES: dict[str, LangRules] = {
    "vi": LangRules(".!?…", "", ",;", VI_ABBR),
    "en": LangRules(".!?…", "", ",;", EN_ABBR),
    "es": LangRules(".!?…", "", ",;", ES_ABBR),
    "fr": LangRules(".!?…", "", ",;", FR_ABBR),
    "pt": LangRules(".!?…", "", ",;", PT_ABBR),
    "ar": LangRules(".!؟?", "؟", "،؛", AR_ABBR),
    "hi": LangRules(".!?", "।॥", ",", HI_ABBR),
    "zh": LangRules("…?!.", "。！？", "，、；", ZH_ABBR),
}

# Auto mode: union of all terminal, immediate, soft punctuations and abbreviations
LANG_RULES["auto"] = LangRules(
    terminals="".join(set("".join(r.terminals for r in LANG_RULES.values()))),
    immediate="".join(set("".join(r.immediate for r in LANG_RULES.values()))),
    soft="".join(set("".join(r.soft for r in LANG_RULES.values()))),
    abbreviations=frozenset().union(*(r.abbreviations for r in LANG_RULES.values())),
)


def is_cjk(ch: str) -> bool:
    """Check if character belongs to CJK or East Asian ideographic blocks."""
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3040 <= cp <= 0x309F
        or 0x30A0 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def estimate_sec(text: str) -> float:
    """Estimate speech duration in seconds based on script character counts and tags."""
    n_tags = len(TAG_RE.findall(text))
    clean_text = TAG_RE.sub("", text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        return n_tags * TAG_SEC

    cjk_count = sum(1 for ch in clean_text if is_cjk(ch))
    other_count = len(clean_text) - cjk_count
    return cjk_count / CJK_CPS + other_count / DEFAULT_CPS + n_tags * TAG_SEC


def normalize_tags(text: str, keep_unknown_tags: bool = False, max_tags: int = 2) -> str:
    """Normalize vocalization tags: canonical spelling, removal of unknown/excess tags."""
    tags_found: list[tuple[int, int, str]] = []

    for match in TAG_RE.finditer(text):
        tag_raw = match.group(1).strip()
        tag_norm = _TAG_CANONICAL.get(tag_raw.lower())

        if tag_norm is not None:
            tags_found.append((match.start(), match.end(), f"[{tag_norm}]"))
        elif keep_unknown_tags:
            tags_found.append((match.start(), match.end(), f"[{tag_raw}]"))
        else:
            log.warning("Unknown tag '[%s]' removed from synthesis text.", tag_raw)
            tags_found.append((match.start(), match.end(), ""))

    # Reconstruct text with valid tags while limiting to max_tags
    pieces: list[str] = []
    last_idx = 0
    valid_tag_count = 0

    for start, end, repl in tags_found:
        pieces.append(text[last_idx:start])
        if repl:
            if valid_tag_count < max_tags:
                pieces.append(repl)
                valid_tag_count += 1
            else:
                log.warning("Excess tag '%s' removed (max %d tags/sentence).", repl, max_tags)
        last_idx = end
    pieces.append(text[last_idx:])
    res = "".join(pieces)
    return re.sub(r"[ \t]+", " ", res).strip()


class StreamingChunker:
    """Two-tier tag-aware streaming text chunker."""

    def __init__(
        self,
        lang: str = "auto",
        default_style: str | None = None,
        block_target_sec: tuple[float, float] = (10.0, 16.0),
        first_block_min_sec: float = 3.0,
        short_sentence_sec: float = 1.2,
        keep_unknown_tags: bool = False,
    ) -> None:
        self.lang = lang.lower()
        self.rules = LANG_RULES.get(self.lang, LANG_RULES["auto"])
        self.default_style = default_style
        self.current_style = default_style
        self.block_target_sec = block_target_sec
        self.first_block_min_sec = first_block_min_sec
        self.short_sentence_sec = short_sentence_sec
        self.keep_unknown_tags = keep_unknown_tags

        self._buffer: str = ""
        self._is_first_block: bool = True
        self._accumulated_sentences: list[tuple[str, str, str | None]] = []
        # Tuples: (sentence_text, boundary_type, style)
        # Track the last chunk emitted so orphan short trailing sentences can be appended.
        self._last_emitted_chunk: Chunk | None = None

    def feed(self, text_delta: str) -> list[Chunk]:
        """Feed text increment and extract ready synthesized blocks."""
        if not text_delta:
            return []

        self._buffer += text_delta
        return self._process_buffer(is_flush=False)

    def flush(self) -> list[Chunk]:
        """Flush any pending sentences or buffered text."""
        chunks = self._process_buffer(is_flush=True)
        self._buffer = ""
        return chunks

    def _process_buffer(self, is_flush: bool) -> list[Chunk]:
        chunks: list[Chunk] = []

        while True:
            # Check for leading style tag: (style)
            # Full-width parentheses （ ） are CJK and treated as text
            stripped = self._buffer.lstrip()
            if stripped.startswith("("):
                close_pos = stripped.find(")")
                if close_pos != -1:
                    style_content = stripped[1:close_pos].strip()
                    # Check for non-ASCII warning
                    if not all(ord(c) < 128 for c in style_content):
                        log.warning(
                            "Style instruction contains non-ASCII characters: '%s'",
                            style_content,
                        )
                    # Style boundary: if we already have accumulated sentences, flush them
                    if self._accumulated_sentences:
                        chunks.extend(self._commit_block(forced=True))

                    self.current_style = style_content if style_content else None
                    # Advance buffer past (style)
                    self._buffer = stripped[close_pos + 1 :].lstrip()
                    continue
                elif not is_flush:
                    # Incomplete (style tag, wait for closing parenthesis
                    break

            # Find next sentence boundary
            split_idx, b_type, tail_advance = self._find_sentence_boundary(self._buffer, is_flush=is_flush)
            if split_idx is None:
                break

            sentence_raw = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx + tail_advance :].lstrip()

            if sentence_raw:
                norm_sentence = normalize_tags(sentence_raw, keep_unknown_tags=self.keep_unknown_tags)
                if norm_sentence:
                    self._append_sentence(norm_sentence, b_type)

        if is_flush:
            # Handle any leftover in buffer
            leftover = self._buffer.strip()
            if leftover:
                norm_leftover = normalize_tags(leftover, keep_unknown_tags=self.keep_unknown_tags)
                if norm_leftover:
                    self._append_sentence(norm_leftover, "sentence")
            self._buffer = ""

        # Check and build blocks from accumulated sentences
        ready_blocks = self._check_and_build_blocks(is_flush=is_flush)
        chunks.extend(ready_blocks)

        return chunks

    def _append_sentence(self, text: str, b_type: str) -> None:
        """Queue a sentence, joining it to the previous one when it opens with a [tag].

        A vocalization tag at the start of its own block sits right after a block boundary,
        where it is weak and the first word gets distorted. Keeping it inside the previous
        sentence's block lets the model produce the tag mid-utterance. Only merges within
        the same style, never across a paragraph break, and never beyond the block limit.
        """
        acc = self._accumulated_sentences
        if acc and TAG_RE.match(text):
            prev_text, prev_b_type, prev_style = acc[-1]
            merged = f"{prev_text} {text}"
            if (
                prev_style == self.current_style
                and prev_b_type != "paragraph"
                and estimate_sec(merged) <= self.block_target_sec[1]
            ):
                acc[-1] = (merged, b_type, prev_style)
                return
        acc.append((text, b_type, self.current_style))

    @staticmethod
    def _compute_protected_spans(text: str) -> list[tuple[int, int]]:
        """Pre-compute sorted, non-overlapping spans of brackets [...] and protected numbers."""
        spans: list[tuple[int, int]] = []
        for m in re.finditer(r"\[[^\]]*\]", text):
            spans.append((m.start(), m.end()))
        for m in NUMBER_PROTECT_RE.finditer(text):
            spans.append((m.start(), m.end()))
        if not spans:
            return []
        spans.sort(key=lambda s: s[0])
        merged: list[tuple[int, int]] = [spans[0]]
        for s, e in spans[1:]:
            last_s, last_e = merged[-1]
            if s <= last_e:
                merged[-1] = (last_s, max(last_e, e))
            else:
                merged.append((s, e))
        return merged

    @staticmethod
    def _is_in_spans(idx: int, spans: list[tuple[int, int]]) -> bool:
        """Check if index falls within any pre-computed protected span."""
        return any(s <= idx < e for s, e in spans)

    def _is_inside_protected_range(self, idx: int, text: str) -> bool:
        """Check if index falls within brackets [...] or mid-sentence numbers."""
        spans = self._compute_protected_spans(text)
        return self._is_in_spans(idx, spans)

    def _find_sentence_boundary(self, text: str, is_flush: bool) -> tuple[int | None, str, int]:
        """Find the earliest valid sentence boundary in text.

        Returns (split_index, boundary_type, tail_chars_to_skip).
        """
        n = len(text)
        if n == 0:
            return None, "sentence", 0

        protected_spans = self._compute_protected_spans(text)

        i = 0
        while i < n:
            # Skip protected ranges fast
            span_match = next((e for s, e in protected_spans if s <= i < e), None)
            if span_match is not None:
                i = span_match
                continue

            # 1. Paragraph boundary: \n\n
            if text[i : i + 2] == "\n\n":
                skip = 2
                while i + skip < n and text[i + skip] in "\r\n ":
                    skip += 1
                return i, "paragraph", skip

            ch = text[i]

            # 2. Immediate punctuation (Chinese 。, Hindi । ॥, Arabic ؟)
            if ch in self.rules.immediate:
                end_idx = i + 1
                while end_idx < n and text[end_idx] in "\"'”’»）":
                    end_idx += 1
                skip = 0
                has_paragraph_break = False
                while end_idx + skip < n and text[end_idx + skip] in " \t\r\n":
                    if "\n\n" in text[end_idx : end_idx + skip + 1]:
                        has_paragraph_break = True
                    skip += 1
                b_type = "paragraph" if has_paragraph_break else "sentence"
                return end_idx, b_type, skip

            # 3. Terminal punctuation (. ! ? … etc.)
            if ch in self.rules.terminals:
                # Check for ellipsis: ... or …
                is_ellipsis = (text[i : i + 3] == "...") or (ch == "…")
                if is_ellipsis:
                    ell_len = 3 if text[i : i + 3] == "..." else 1
                    after_ell = i + ell_len
                    if after_ell >= n and not is_flush:
                        return None, "sentence", 0

                    lookahead_idx = after_ell
                    while lookahead_idx < n and text[lookahead_idx] in " \t":
                        lookahead_idx += 1

                    if lookahead_idx < n:
                        next_ch = text[lookahead_idx]
                        if next_ch.islower():
                            i = after_ell
                            continue
                    elif not is_flush:
                        return None, "sentence", 0

                    end_idx = after_ell
                    while end_idx < n and text[end_idx] in "\"'”’»":
                        end_idx += 1
                    skip = 0
                    has_paragraph_break = False
                    while end_idx + skip < n and text[end_idx + skip] in " \t\r\n":
                        if "\n\n" in text[end_idx : end_idx + skip + 1]:
                            has_paragraph_break = True
                        skip += 1
                    b_type = "paragraph" if has_paragraph_break else "sentence"
                    return end_idx, b_type, skip

                # Single letter abbreviation lookahead
                if ch == "." and i > 0 and text[i - 1].isupper() and (i == 1 or not text[i - 2].isalpha()):
                    after_dot = i + 1
                    while after_dot < n and text[after_dot] in " \t":
                        after_dot += 1
                    if after_dot < n:
                        if text[after_dot].isupper():
                            i += 1
                            continue
                    elif not is_flush:
                        return None, "sentence", 0

                # Check known abbreviations (TP., Mr., etc.)
                is_abbr = False
                for abbr in self.rules.abbreviations:
                    abbr_len = len(abbr)
                    if i + 1 >= abbr_len:
                        start_abbr = i + 1 - abbr_len
                        candidate = text[start_abbr : i + 1]
                        if candidate == abbr and (start_abbr == 0 or not text[start_abbr - 1].isalpha()):
                            is_abbr = True
                            break
                if is_abbr:
                    i += 1
                    continue

                # Check character after terminal
                end_idx = i + 1
                while end_idx < n and text[end_idx] in "\"'”’»":
                    end_idx += 1

                if end_idx >= n:
                    if is_flush:
                        return end_idx, "sentence", 0
                    return None, "sentence", 0

                next_c = text[end_idx]
                if next_c in " \t\r\n\u00a0\u202f":
                    skip = 0
                    has_paragraph_break = False
                    while end_idx + skip < n and text[end_idx + skip] in " \t\r\n\u00a0\u202f":
                        if "\n\n" in text[end_idx : end_idx + skip + 1]:
                            has_paragraph_break = True
                        skip += 1
                    b_type = "paragraph" if has_paragraph_break else "sentence"
                    return end_idx, b_type, skip

            i += 1

        return None, "sentence", 0

    def _check_and_build_blocks(self, is_flush: bool) -> list[Chunk]:
        """Group accumulated sentences into blocks according to duration targets."""
        chunks: list[Chunk] = []

        # Merge short sentences (< 1.2s) in _accumulated_sentences first.
        # If is_flush and only a single short orphan remains with no in-memory neighbor,
        # attempt to append it to the previously emitted chunk (_last_emitted_chunk).
        merged = self._merge_short_sentences(self._accumulated_sentences, is_flush=is_flush)

        if (
            is_flush
            and len(merged) == 1
            and estimate_sec(merged[0][0]) < self.short_sentence_sec
            and self._last_emitted_chunk is not None
            and self._last_emitted_chunk.style == merged[0][2]
        ):
            # Emit only the remaining orphan sentence with boundary "end"
            # Never re-emit prev.text which was already streamed to the listener
            orphan_text, _, orphan_style = merged[0]
            corrected = Chunk(text=orphan_text, style=orphan_style, boundary_type="end")
            chunks.append(corrected)
            self._last_emitted_chunk = corrected
            self._accumulated_sentences = []
            return chunks

        self._accumulated_sentences = merged

        while self._accumulated_sentences:
            total_sec = 0.0
            commit_idx = -1
            block_style = self._accumulated_sentences[0][2]

            max_target = self.block_target_sec[1]

            for idx, (sent_text, b_type, s_style) in enumerate(self._accumulated_sentences):
                if idx > 0 and s_style != block_style:
                    commit_idx = idx
                    break

                new_total = total_sec + estimate_sec(sent_text)
                if idx > 0 and new_total >= max_target:
                    # Adding this sentence would overflow the block: commit what came before
                    commit_idx = idx
                    break
                if (
                    (self._is_first_block and new_total >= self.first_block_min_sec)
                    or b_type == "paragraph"
                    or new_total >= max_target
                ):
                    commit_idx = idx + 1
                    break

                total_sec = new_total

            if commit_idx == -1:
                if is_flush:
                    commit_idx = len(self._accumulated_sentences)
                else:
                    break

            to_commit = self._accumulated_sentences[:commit_idx]
            self._accumulated_sentences = self._accumulated_sentences[commit_idx:]

            # The committed sentences form one block: one model call keeps prosody continuous
            # across sentences instead of restarting the voice at every full stop. A lone
            # sentence longer than the block limit is still split at soft punctuation.
            block_text = " ".join(text_part for text_part, _, _ in to_commit)
            block_b_type = to_commit[-1][1]
            block_style_out = to_commit[0][2]
            split_parts = self._split_long_sentence_if_needed(block_text, original_b_type=block_b_type)
            for p_idx, (part, part_b_type) in enumerate(split_parts):
                is_final_chunk = (
                    is_flush and not self._accumulated_sentences and p_idx == len(split_parts) - 1
                )
                b: Literal["soft", "sentence", "paragraph", "end"] = "end" if is_final_chunk else part_b_type
                chunk = Chunk(text=part, style=block_style_out, boundary_type=b)
                chunks.append(chunk)
                self._last_emitted_chunk = chunk
                self._is_first_block = False

        return chunks

    def _merge_short_sentences(
        self,
        sentences: list[tuple[str, str, str | None]],
        is_flush: bool,
    ) -> list[tuple[str, str, str | None]]:
        """Merge sentences < 1.2s into adjacent sentences."""
        if not sentences:
            return []

        res: list[tuple[str, str, str | None]] = list(sentences)
        changed = True

        while changed:
            changed = False
            n = len(res)
            for i in range(n):
                text_i, b_type_i, style_i = res[i]
                dur_i = estimate_sec(text_i)
                if dur_i < self.short_sentence_sec:
                    # Merge into next sentence if available and matching style
                    if i + 1 < n and res[i + 1][2] == style_i:
                        next_text, next_b, next_s = res[i + 1]
                        res[i] = (f"{text_i} {next_text}".strip(), next_b, next_s)
                        res.pop(i + 1)
                        changed = True
                        break
                    # If last sentence and flush, merge into previous if matching style
                    elif i == n - 1 and i > 0 and is_flush and res[i - 1][2] == style_i:
                        prev_text, prev_b, prev_s = res[i - 1]
                        res[i - 1] = (f"{prev_text} {text_i}".strip(), b_type_i, prev_s)
                        res.pop(i)
                        changed = True
                        break

        return res

    def _split_long_sentence_if_needed(
        self, text: str, original_b_type: str = "sentence"
    ) -> list[tuple[str, Literal["soft", "sentence", "paragraph", "end"]]]:
        """Split a long sentence (> 16.0s) at soft punctuation, spaces, or hard cut."""
        target_b_type = (
            original_b_type if original_b_type in ("soft", "sentence", "paragraph", "end") else "sentence"
        )
        if estimate_sec(text) <= self.block_target_sec[1]:
            return [(text, target_b_type)]  # type: ignore[return-value]

        max_sec = self.block_target_sec[1]
        parts: list[tuple[str, Literal["soft", "sentence", "paragraph", "end"]]] = []
        rem = text.strip()

        while estimate_sec(rem) > max_sec:
            split_idx = -1
            best_diff = float("inf")
            target_cut_sec = (self.block_target_sec[0] + self.block_target_sec[1]) / 2.0
            spans = self._compute_protected_spans(rem)

            for m in re.finditer(f"[{re.escape(self.rules.soft)}]", rem):
                idx = m.end()
                if self._is_in_spans(idx, spans):
                    continue
                sec = estimate_sec(rem[:idx])
                if sec <= max_sec:
                    diff = abs(sec - target_cut_sec)
                    if diff < best_diff:
                        best_diff = diff
                        split_idx = idx

            if split_idx == -1:
                for m in re.finditer(r"\s+", rem):
                    idx = m.start()
                    if self._is_in_spans(idx, spans):
                        continue
                    sec = estimate_sec(rem[:idx])
                    if sec <= max_sec:
                        diff = abs(sec - target_cut_sec)
                        if diff < best_diff:
                            best_diff = diff
                            split_idx = idx

            if split_idx == -1:
                char_target = int(target_cut_sec * CJK_CPS)
                split_idx = min(len(rem), max(5, char_target))

            head = rem[:split_idx].strip()
            rem = rem[split_idx:].strip()
            if head:
                parts.append((head, "soft"))

        if rem:
            parts.append((rem, target_b_type))  # type: ignore[arg-type]

        return parts

    def _commit_block(self, forced: bool = False) -> list[Chunk]:
        """Force commit current accumulated sentences."""
        return self._check_and_build_blocks(is_flush=forced)


def split_text(text: str, **kwargs) -> list[Chunk]:
    """Convenience utility to split a complete text into synthesizable chunks."""
    chunker = StreamingChunker(**kwargs)
    chunker._buffer = text
    return chunker.flush()
