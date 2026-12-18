from voice_assistant.metrics import LatencyRecorder, _percentile, summarize, timed


def test_percentiles_of_a_known_list():
    values = [1, 2, 3, 4, 5]
    assert _percentile(values, 50) == 3
    assert _percentile(values, 0) == 1
    assert _percentile(values, 100) == 5
    assert 3.5 < _percentile(values, 90) <= 5


def test_percentile_of_one_value():
    assert _percentile([7.0], 90) == 7.0


def test_recorder_summarises_stages():
    recorder = LatencyRecorder()
    for value in (10, 20, 30, 40):
        recorder.add("stt", value)
    stats = recorder.stats("stt")
    assert stats.count == 4
    assert stats.mean == 25
    assert stats.minimum == 10
    assert stats.maximum == 40
    assert recorder.stats("missing") is None


def test_recorder_keeps_turns():
    recorder = LatencyRecorder()
    recorder.record_turn({"stt": 100, "e2e_first_audio": 400})
    assert recorder.turns[0]["stt"] == 100


def test_timed_context_manager_records():
    recorder = LatencyRecorder()
    with timed(recorder, "work"):
        pass
    assert recorder.samples["work"][0] >= 0


def test_timed_without_recorder_is_harmless():
    with timed(None, "work") as timer:
        pass
    assert timer.elapsed_ms >= 0


def test_markdown_table_has_a_row_per_stage():
    recorder = LatencyRecorder()
    recorder.add("stt", 12)
    recorder.add("tts", 30)
    table = recorder.markdown_table()
    assert "| stt |" in table and "| tts |" in table
    assert table.splitlines()[0].startswith("| stage")


def test_to_json_writes_stages(tmp_path):
    recorder = LatencyRecorder()
    recorder.add("stt", 5)
    path = tmp_path / "latency.json"
    recorder.to_json(str(path))
    assert "stt" in path.read_text(encoding="utf-8")


def test_summarize_empty():
    assert summarize([]) == {"count": 0}
