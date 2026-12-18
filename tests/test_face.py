import numpy as np

from voice_assistant.config import FaceConfig
from voice_assistant.face import FaceParams, FaceRenderer


def renderer(**kwargs) -> FaceRenderer:
    config = FaceConfig(width=240, height=240, supersample=2, **kwargs)
    return FaceRenderer(config)


def test_frame_has_the_configured_size():
    frame = renderer().render(FaceParams())
    assert frame.shape == (240, 240, 3)
    assert frame.dtype == np.uint8


def test_mouth_open_changes_the_pixels():
    r = renderer()
    closed = r.render(FaceParams(emotion="neutral", mouth_open=0.0)).astype(np.int16)
    open_mouth = r.render(FaceParams(emotion="neutral", mouth_open=0.9)).astype(np.int16)
    assert np.abs(closed - open_mouth).mean() > 0.1


def test_blink_changes_the_pixels():
    r = renderer()
    awake = r.render(FaceParams(blink=0.0)).astype(np.int16)
    blinking = r.render(FaceParams(blink=0.95)).astype(np.int16)
    assert np.abs(awake - blinking).mean() > 0.5


def test_emotions_differ_from_each_other():
    r = renderer()
    neutral = r.render(FaceParams(emotion="neutral")).astype(np.int16)
    happy = r.render(FaceParams(emotion="happy")).astype(np.int16)
    surprised = r.render(FaceParams(emotion="surprised")).astype(np.int16)
    assert np.abs(neutral - happy).mean() > 0.15
    assert np.abs(neutral - surprised).mean() > 0.1


def test_jpeg_bytes_are_a_jpeg():
    data = renderer().to_jpeg(FaceParams(), quality=70)
    assert data[:2] == b"\xff\xd8"
    assert len(data) > 1000


def test_hud_can_be_switched_off():
    with_hud = renderer(show_hud=True).render(FaceParams(status="speaking", hud_text="x"))
    without = renderer(show_hud=False).render(FaceParams(status="speaking", hud_text="x"))
    assert np.abs(with_hud.astype(np.int16) - without.astype(np.int16)).mean() > 0.05


def test_render_is_deterministic():
    r = renderer()
    a = r.render(FaceParams(mouth_open=0.4, emotion="thinking"))
    b = r.render(FaceParams(mouth_open=0.4, emotion="thinking"))
    assert np.array_equal(a, b)


def test_glow_adds_light_around_the_head():
    r = renderer()
    plain = r.render(FaceParams(glow=0.0))
    glowing = r.render(FaceParams(glow=1.0))
    assert glowing.mean() > plain.mean()


def test_unknown_emotion_falls_back():
    frame = renderer().render(FaceParams(emotion="furious"))
    assert frame.shape == (240, 240, 3)
