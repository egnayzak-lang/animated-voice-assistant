from voice_assistant.emotion import (
    EmotionTagStripper,
    infer_emotion,
    normalize_emotion,
    split_emotion,
)


def test_split_emotion_removes_the_tag():
    text, emotion = split_emotion("أهلاً بيك [[emotion:happy]]")
    assert text == "أهلاً بيك"
    assert emotion == "happy"


def test_split_emotion_without_tag_infers_from_words():
    text, emotion = split_emotion("تمام، أنا مبسوط")
    assert emotion == "happy"
    assert text == "تمام، أنا مبسوط"


def test_unknown_emotion_falls_back_to_neutral():
    assert normalize_emotion("angry") == "neutral"
    assert normalize_emotion(None) == "neutral"
    assert normalize_emotion("HAPPY") == "happy"


def test_stripper_handles_tag_split_across_deltas():
    stripper = EmotionTagStripper()
    out = "".join(stripper.feed(part) for part in ["أهلاً", " بيك [[emo", "tion:hap", "py]]"])
    out += stripper.flush()
    assert out.strip() == "أهلاً بيك"
    assert stripper.emotion == "happy"


def test_stripper_does_not_leak_partial_brackets():
    stripper = EmotionTagStripper()
    emitted = ""
    for char in "كلام [[emotion:sad]]":
        emitted += stripper.feed(char)
    emitted += stripper.flush()
    assert "[[" not in emitted
    assert emitted.strip() == "كلام"
    assert stripper.emotion == "sad"


def test_stripper_passes_plain_text_through():
    stripper = EmotionTagStripper()
    out = stripper.feed("مفيش تاج هنا") + stripper.flush()
    assert out == "مفيش تاج هنا"


def test_infer_emotion_defaults_to_neutral():
    assert infer_emotion("الساعة دلوقتي 1:41") == "neutral"
