import numpy as np

from voice_assistant.animator import (
    STATUS_IDLE,
    STATUS_LISTENING,
    STATUS_SPEAKING,
    STATUS_THINKING,
    FaceAnimator,
)
from voice_assistant.config import FaceConfig
from voice_assistant.lipsync import LipSync, VisemeTrack


def tone(duration=1.0, sr=24000):
    t = np.arange(int(sr * duration)) / sr
    return (0.4 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)


def animator() -> FaceAnimator:
    return FaceAnimator(FaceConfig(seed=3))


def test_blinks_happen_and_end():
    a = animator()
    values = [a.blink_at(t / 30) for t in range(0, 300)]
    assert max(values) > 0.9
    assert min(values) < 0.05


def test_blink_is_a_smooth_curve():
    a = animator()
    start = a._blinks[0][0]
    middle = a.blink_at(start + a._blinks[0][1] / 2)
    assert middle > 0.8


def test_idle_face_has_no_mouth_movement():
    a = animator()
    a.set_status(STATUS_IDLE)
    params = a.state_at(1.0)
    assert params.mouth_open == 0.0


def test_speaking_follows_the_viseme_track():
    a = animator()
    a.set_status(STATUS_SPEAKING)
    track = VisemeTrack(LipSync(fps=30).track(tone(1.0), 24000))
    a.schedule_speech(0.0, track)
    opens = [a.state_at(t / 30).mouth_open for t in range(3, 27)]
    assert max(opens) > 0.5


def test_speech_outside_its_window_is_ignored():
    a = animator()
    a.set_status(STATUS_SPEAKING)
    track = VisemeTrack(LipSync(fps=30).track(tone(0.5), 24000))
    a.schedule_speech(5.0, track)
    assert a.state_at(1.0).mouth_open == 0.0


def test_listening_opens_the_eyes():
    a = animator()
    a.set_status(STATUS_LISTENING)
    assert a.state_at(0.5).eye_open > 1.0


def test_thinking_looks_away():
    a = animator()
    a.set_status(STATUS_THINKING)
    params = a.state_at(0.5)
    assert params.gaze_y < -0.2


def test_emotion_is_remembered():
    a = animator()
    a.set_emotion("happy", at=0.0)
    assert a.state_at(2.0).emotion == "happy"


def test_head_moves_with_breathing():
    a = animator()
    ys = [a.state_at(t / 10).head_y for t in range(0, 60)]
    assert max(ys) - min(ys) > 0.2


def test_clear_speech_removes_finished_segments():
    a = animator()
    track = VisemeTrack(LipSync(fps=30).track(tone(0.5), 24000))
    a.schedule_speech(0.0, track)
    a.clear_speech(before=10.0)
    assert a.segments == []
