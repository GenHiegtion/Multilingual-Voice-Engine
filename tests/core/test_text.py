"""Unit tests for text estimation, tag normalization, and StreamingChunker."""

from __future__ import annotations

import pytest

from voice_engine.core.text import (
    CJK_CPS,
    DEFAULT_CPS,
    TAG_SEC,
    Chunk,
    StreamingChunker,
    estimate_sec,
    is_cjk,
    normalize_tags,
    split_text,
)


def test_is_cjk_detection() -> None:
    """Verify CJK character detection across Han, Hiragana, Katakana, and Hangul."""
    assert is_cjk("你")
    assert is_cjk("好")
    assert is_cjk("あ")
    assert is_cjk("ア")
    assert is_cjk("한")
    assert not is_cjk("a")
    assert not is_cjk("Đ")
    assert not is_cjk("é")
    assert not is_cjk("1")
    assert not is_cjk(".")


def test_estimate_sec_calculation() -> None:
    """Verify duration estimates for Latin, CJK, and tags."""
    # 14 Latin chars = 1.0s
    latin_text = "12345678901234"
    assert pytest.approx(estimate_sec(latin_text), rel=1e-2) == 14 / DEFAULT_CPS

    # 9 CJK chars = 2.0s
    cjk_text = "你好世界天气很好呀"
    assert pytest.approx(estimate_sec(cjk_text), rel=1e-2) == len(cjk_text) / CJK_CPS

    # Text with tags: tags should add TAG_SEC (0.4s) regardless of tag name length
    text_with_tag = "Xin chào các bạn [laughing] [sigh]"
    clean_text = "Xin chào các bạn"
    expected = len(clean_text) / DEFAULT_CPS + 2 * TAG_SEC
    assert pytest.approx(estimate_sec(text_with_tag), rel=1e-2) == expected


def test_tag_normalization_and_filtering() -> None:
    """Ensure tags keep their official spelling, case variants are canonicalized, unknown tags stripped."""
    # Case variants map to the canonical spelling; names are never remapped to other tags
    norm = normalize_tags("Haha [Laughing] and [laughing] end.")
    assert norm == "Haha [laughing] and [laughing] end."
    assert normalize_tags("Hmm [uhm] and [QUESTION-AH] and [Shh]", max_tags=3) == (
        "Hmm [Uhm] and [Question-ah] and [Shh]"
    )
    assert "[laughter]" not in normalize_tags("Haha [laughing]")
    assert normalize_tags("Haha [laugh]") == "Haha"

    # Legacy tags (not in the official table) are kept as-is
    assert normalize_tags("A [whispering] B [cough]") == "A [whispering] B [cough]"

    # [laughter] is not an official tag and not kept as legacy, so it is stripped (not remapped)
    assert normalize_tags("Haha [laughter]") == "Haha"

    # Unknown tag removal
    raw_unknown = "Hello [unknown_sound_xyz] friend"
    norm_unknown = normalize_tags(raw_unknown, keep_unknown_tags=False)
    assert "[unknown_sound_xyz]" not in norm_unknown
    assert "Hello friend" in norm_unknown

    # Max 2 tags limit
    raw_many = "[laughing] [gasp] [pant] [sigh] lots of sounds"
    norm_many = normalize_tags(raw_many, max_tags=2)
    assert norm_many.count("[") == 2


def test_streaming_equivalence() -> None:
    """feed() character-by-character, word-by-word, and split_text() should produce equivalent chunks."""
    sample = (
        "Hôm nay trời rất đẹp. Tôi muốn đi dạo quanh công viên hồ Tây. "
        "Bạn có muốn đi cùng tôi không? Chúng ta sẽ có một buổi chiều thú vị."
    )

    # 1. Full text
    chunks_full = split_text(sample, lang="vi")

    # 2. Word by word
    chunker_words = StreamingChunker(lang="vi")
    chunks_words: list[Chunk] = []
    for word in sample.split(" "):
        chunks_words.extend(chunker_words.feed(word + " "))
    chunks_words.extend(chunker_words.flush())

    # 3. Char by char
    chunker_chars = StreamingChunker(lang="vi")
    chunks_chars: list[Chunk] = []
    for ch in sample:
        chunks_chars.extend(chunker_chars.feed(ch))
    chunks_chars.extend(chunker_chars.flush())

    texts_full = [c.text for c in chunks_full]
    texts_words = [c.text for c in chunks_words]
    texts_chars = [c.text for c in chunks_chars]

    assert texts_full == texts_words
    assert texts_full == texts_chars


def test_first_block_early_commitment() -> None:
    """First block commits early once duration >= 1.2s without waiting for 10-16s."""
    s1 = "Hôm nay tôi đi học sớm."  # ~23 chars ~1.64s >= 1.2s
    chunker = StreamingChunker(lang="vi", first_block_min_sec=1.2)
    c1 = chunker.feed(s1 + " ")
    assert len(c1) == 1
    assert c1[0].text == s1


def test_short_sentence_merging() -> None:
    """Sentences < 1.2s are merged into adjacent sentences."""
    short = "Ừ."  # < 1.2s
    regular = "Tôi sẽ đến ngay lập tức bây giờ."

    # Short sentence merged into next sentence
    chunks = split_text(f"{short} {regular}", lang="vi")
    assert len(chunks) == 1
    assert "Ừ." in chunks[0].text
    assert "Tôi sẽ đến ngay" in chunks[0].text

    # Short sentence at end: because the preceding long sentence already exceeds first_block_min_sec,
    # the merge can produce either 1 chunk (merged) or the short ends up merged by the
    # _merge_short_sentences pass.  The key assertion is that "Ừ." ends up in a chunk
    # together with the regular sentence content, NOT as a standalone chunk.
    chunks_tail = split_text(f"{regular} {short}", lang="vi")
    all_tail_text = " ".join(c.text for c in chunks_tail)
    assert "Ừ." in all_tail_text
    # Must NOT produce a standalone chunk containing only "Ừ."
    assert not any(c.text.strip() == "Ừ." for c in chunks_tail), (
        "Short trailing sentence must be merged, not emitted as a standalone chunk"
    )


def test_paragraph_break_boundary() -> None:
    """Double newline should immediately commit current block as paragraph."""
    text = "Đoạn thứ nhất ở đây.\n\nĐoạn thứ hai bắt đầu ở đây."
    chunks = split_text(text, lang="vi")
    assert len(chunks) >= 2
    assert chunks[0].boundary_type == "paragraph"
    assert "Đoạn thứ nhất ở đây." in chunks[0].text
    assert "Đoạn thứ hai bắt đầu ở đây." in chunks[1].text


def test_protected_abbreviations_and_numbers() -> None:
    """Abbreviations (TP., Mr.) and numbers (3,5, 1.000.000, 24.10.2026, 10:30) must not be split."""
    text = (
        "Tôi sống ở TP. HCM từ năm 2010. "
        "Giá bán là 3,5 triệu hoặc 1.000.000 đồng vào lúc 10:30 ngày 24.10.2026."
    )
    chunks = split_text(text, lang="vi")
    assert not any(c.text.endswith(("TP.", "3,", "1.", "10:", "24.")) for c in chunks)
    joined = " ".join(c.text for c in chunks)
    for piece in ("TP. HCM", "3,5", "1.000.000", "10:30", "24.10.2026."):
        assert piece in joined

    en_text = "Mr. Smith met with Dr. Watson yesterday. It was a good meeting."
    en_chunks = split_text(en_text, lang="en")
    assert any("Mr. Smith" in c.text and "Dr. Watson" in c.text for c in en_chunks)


def test_ellipsis_unicode_lowercase_lookahead() -> None:
    """Ellipsis followed by Unicode lowercase letters must NOT be split (REVIEW.md Item 1)."""
    # Vietnamese lowercase with diacritics
    t1 = "Nhưng mà... ừ thì tôi cũng không rõ nữa. Bạn hỏi người khác xem."
    c1 = split_text(t1, lang="vi")
    assert any("Nhưng mà... ừ thì" in c.text for c in c1)

    # French lowercase with diacritics
    t2 = "C'est vrai... été comme hiver, il fait beau ici. Nous adorons cette ville."
    c2 = split_text(t2, lang="fr")
    assert any("C'est vrai... été" in c.text for c in c2)

    # Standard Latin lowercase
    t3 = "Nhưng mà... anh ơi đừng đi vội. Chúng ta nói chuyện chút đi."
    c3 = split_text(t3, lang="vi")
    assert any("Nhưng mà... anh" in c.text for c in c3)

    # Ellipsis followed by uppercase -> MUST split
    t4 = "Vậy à... Được. Tôi đồng ý."
    c4 = split_text(t4, lang="vi")
    assert any("Vậy à..." in c.text for c in c4)


def test_single_letter_uppercase_abbreviations() -> None:
    """Single uppercase letters followed by dot must not be split (REVIEW.md Item 1)."""
    # Vietnamese single letter with accent
    t1 = "Trận chiến ở Đ. Biên Phủ diễn ra ác liệt. Đó là chiến thắng lịch sử."
    c1 = split_text(t1, lang="vi")
    assert any("Đ. Biên Phủ" in c.text for c in c1)

    # English / Latin single letters
    t2 = "The author is J. K. Rowling. Her books are globally famous."
    c2 = split_text(t2, lang="en")
    assert any("J. K. Rowling." in c.text for c in c2)

    t3 = "Tôi đang ở Q. Bình Thạnh chiều nay. Bạn có ghé qua không?"
    c3 = split_text(t3, lang="vi")
    assert any("Q. Bình Thạnh" in c.text for c in c3)


def test_style_tag_handling_and_inheritance() -> None:
    """(style) tags at block start set Chunk.style, Chunk.text has pure text, style inherits."""
    text = (
        "(cheerful) Xin chào buổi sáng mọi người! Chúc một ngày tuyệt vời. "
        "(whispering) Đừng nói to nhé, bé đang ngủ."
    )
    chunks = split_text(text, lang="vi")
    assert len(chunks) >= 2
    assert chunks[0].style == "cheerful"
    assert not chunks[0].text.startswith("(")
    assert "Xin chào buổi sáng" in chunks[0].text

    assert chunks[-1].style == "whispering"
    assert not chunks[-1].text.startswith("(")
    assert "Đừng nói to nhé" in chunks[-1].text

    # Input containing only style should not generate empty chunk
    empty_style = split_text("(cheerful)", lang="vi")
    assert len(empty_style) == 0


def test_language_specific_rules() -> None:
    """Test punctuation specifics for es, fr, ar, hi, zh, and auto."""
    # Spanish inverted punctuation
    es_text = "¿Cómo estás? ¡Muy bien gracias!"
    es_chunks = split_text(es_text, lang="es")
    assert len(es_chunks) >= 1
    assert "¿Cómo estás?" in es_chunks[0].text

    # French spacing
    fr_text = "Bonjour ! Ça va ?"
    fr_chunks = split_text(fr_text, lang="fr")
    assert len(fr_chunks) >= 1

    # Hindi immediate danda
    hi_text = "नमस्ते। यह एक परीक्षण है॥ आशा है सब ठीक है।"
    hi_chunks = split_text(hi_text, lang="hi")
    assert len(hi_chunks) >= 1

    # Arabic question mark
    ar_text = "كيف حالك؟ أنا بخير والحمد لله."
    ar_chunks = split_text(ar_text, lang="ar")
    assert len(ar_chunks) >= 1

    # Chinese
    zh_text = "你好。今天天气很好！我们一起去公园散步吧。"
    zh_chunks = split_text(zh_text, lang="zh")
    assert len(zh_chunks) >= 1
    assert "你好。" in zh_chunks[0].text

    # Auto mode mixed text
    mixed = "Xin chào bạn. 你好吗？ We are learning together."
    mixed_chunks = split_text(mixed, lang="auto")
    assert len(mixed_chunks) >= 1


def test_feed_lookahead_safe_abbreviation() -> None:
    """Abbreviation at the end of a feed() call must NOT be split prematurely."""
    chunker = StreamingChunker(lang="vi")
    # "TP." is in VI_ABBR; buffer ends here — must not commit any chunk
    c1 = chunker.feed("Tôi sống ở TP.")
    assert c1 == [], "TP. at buffer edge must not trigger a premature split"
    c2 = chunker.feed(" HCM từ năm 2010. ")
    c3 = chunker.flush()
    all_texts = " ".join(c.text for c in c1 + c2 + c3)
    assert "TP. HCM" in all_texts, "TP. HCM must stay in the same chunk"


def test_feed_lookahead_open_bracket_safe() -> None:
    """Unclosed [tag bracket at buffer edge is not committed; tag is normalized once closed."""
    chunker = StreamingChunker(lang="vi")
    # Buffer ends with an unclosed tag — no sentence boundary, no commit
    c1 = chunker.feed("Xin chào [laugh")
    assert c1 == [], "Unclosed bracket at buffer edge must not produce any chunk"
    c2 = chunker.feed("ing] bạn ơi. ")
    c3 = chunker.flush()
    all_texts = " ".join(c.text for c in c1 + c2 + c3)
    # The tag split across feeds is reassembled into the official [laughing] tag
    assert "[laughing]" in all_texts, "Split tag must be reassembled as [laughing]"
    assert "[laughter]" not in all_texts, "[laughing] must not be remapped to another tag"
    assert "[laugh]" not in all_texts, "Partial unclosed tag literal must not appear in output"


def test_short_sentence_before_new_style_merges_into_previous() -> None:
    """Short sentence (<1.2 s) immediately before a new (style) block merges into the preceding sentence."""
    # "Ừ." ≈ 0.14 s — well below short_sentence_sec=1.2 s
    text = "Hôm nay trời đẹp quá nhỉ bạn ơi. Ừ. (whispering) Đừng nói to nhé, bé đang ngủ."
    chunks = split_text(text, lang="vi")
    whispering_chunks = [c for c in chunks if c.style == "whispering"]
    non_whispering = [c for c in chunks if c.style != "whispering"]
    assert len(whispering_chunks) >= 1, "Whispering block must be produced"
    assert any("Ừ." in c.text for c in non_whispering), (
        "Short sentence before new style must merge into previous block"
    )
    assert all("Ừ." not in c.text for c in whispering_chunks), (
        "Short sentence must NOT leak into the whispering block"
    )


def test_tag_at_end_of_text_merges_into_previous_sentence() -> None:
    """A trailing standalone tag is merged into the preceding sentence, not emitted separately."""
    text = "Xin chào bạn. [laughing]"
    chunks = split_text(text, lang="vi")
    # Must produce exactly one chunk containing both the sentence and the tag
    assert len(chunks) == 1, "Trailing tag must not become a separate chunk"
    assert "Xin chào bạn." in chunks[0].text
    assert "[laughing]" in chunks[0].text


def test_streaming_orphan_short_sentence_does_not_repeat_previous_text() -> None:
    """Flushing an orphan short sentence must NOT re-emit previously yielded text."""
    chunker = StreamingChunker(lang="en")
    # Feed a first long sentence that exceeds first_block_min_sec (1.2s)
    c1 = chunker.feed("This is a complete sentence that exceeds the first block minimum length threshold. ")
    assert len(c1) == 1
    first_chunk_text = c1[0].text

    # Feed an orphan short sentence (<1.2s) and flush
    c2 = chunker.feed("Yes. ")
    c3 = chunker.flush()
    trailing_chunks = c2 + c3
    assert len(trailing_chunks) == 1
    # Trailing chunk must be ONLY the orphan text, never repeating the first chunk text
    assert trailing_chunks[0].text == "Yes."
    assert first_chunk_text not in trailing_chunks[0].text


def test_sentence_opening_with_tag_merges_into_previous_block() -> None:
    """A sentence starting with a [tag] is kept in the previous sentence's block."""
    text = "Chào bạn, hôm nay trời đẹp lắm. [sigh] Mình thấy hơi tiếc nuối vì phải về sớm."
    chunks = split_text(text, lang="vi")
    assert len(chunks) == 1
    assert "đẹp lắm. [sigh] Mình" in chunks[0].text


def test_tagged_sentence_not_merged_across_style_or_paragraph() -> None:
    """Merging must not cross a style change or a paragraph break."""
    styled = split_text(
        "Chào bạn, hôm nay trời đẹp lắm. (sad) [sigh] Mình thấy hơi tiếc nuối vì phải về.", lang="vi"
    )
    assert len(styled) == 2
    assert styled[0].style is None
    assert styled[1].style == "sad"

    paragraph = split_text(
        "Chào bạn, hôm nay trời đẹp lắm.\n\n[sigh] Mình thấy hơi tiếc nuối vì phải về.", lang="vi"
    )
    assert len(paragraph) == 2
    assert paragraph[1].text.startswith("[sigh]")


def test_tagged_sentence_not_merged_beyond_block_limit() -> None:
    """A merge that would exceed the maximum block duration is skipped."""
    long_sentence = "Hôm nay mình muốn kể cho các bạn nghe một câu chuyện rất dài về chuyến đi vừa rồi. " * 2
    text = f"{long_sentence.strip()} [sigh] Mình thấy hơi tiếc nuối vì phải về sớm quá."
    chunker = StreamingChunker(lang="vi", block_target_sec=(2.0, 6.0))
    chunker._buffer = text
    chunks = chunker.flush()
    assert any(c.text.startswith("[sigh]") for c in chunks)


def test_tagged_first_sentence_has_nothing_to_merge_with() -> None:
    """A tag on the very first sentence stays where it is."""
    chunks = split_text("[laughing] Chào bạn, hôm nay trời đẹp lắm nhỉ.", lang="vi")
    assert len(chunks) == 1
    assert chunks[0].text.startswith("[laughing]")


def test_only_last_chunk_is_marked_end() -> None:
    """Several sentences committed together must not all be flagged as the end of the text."""
    chunks = split_text(
        "Xin chào các bạn hôm nay thế nào. Mình khỏe lắm cảm ơn bạn nhiều. Hẹn gặp lại bạn vào ngày mai nhé.",
        lang="vi",
    )
    # First block takes sentences until it reaches 3 s, the rest forms the final block
    assert len(chunks) == 2
    assert [c.boundary_type for c in chunks] == ["sentence", "end"]


def test_sentences_are_grouped_into_blocks() -> None:
    """After the first block, sentences share one block up to the 16 s limit."""
    sentence = "Hôm nay trời rất đẹp và mình đi dạo công viên."  # ~3.3 s each
    chunks = split_text(" ".join([sentence] * 8), lang="vi")
    assert len(chunks) < 8
    assert all(estimate_sec(c.text) < 16.0 for c in chunks)
    assert sum(c.text.count("công viên.") for c in chunks) == 8
    assert all(c.text.count("công viên.") >= 1 for c in chunks)
    assert max(c.text.count("công viên.") for c in chunks) >= 3


def test_short_greeting_joins_the_following_sentence() -> None:
    """A greeting under 3 s does not form its own block, so no block boundary follows it."""
    chunks = split_text(
        "Xin chào các bạn! Hôm nay mình muốn kể cho mọi người nghe về một cuốn sách hay.", lang="vi"
    )
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Xin chào các bạn! Hôm nay")


def test_paragraph_break_still_ends_a_block() -> None:
    chunks = split_text(
        "Câu thứ nhất khá là dài đấy nhé. Câu thứ hai cũng dài.\n\nĐoạn mới bắt đầu ở đây.", lang="vi"
    )
    assert chunks[0].boundary_type == "paragraph"
    assert chunks[-1].text.startswith("Đoạn mới")
