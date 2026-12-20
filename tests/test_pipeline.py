"""Tests for the parts of pipeline.py that run without a GPU, models or network."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline  # noqa: E402

VTT = """WEBVTT

00:00:01.000 --> 00:00:03.500
<c>هيا نلبس</c>

00:00:03.500 --> 00:00:06.000
هيا نلبس
ونروح السوق

00:00:10.000 --> 00:00:12.000
مرحبا
"""


def test_parse_vtt_strips_tags_and_repeated_lines(tmp_path):
    p = tmp_path / "x.ar.vtt"
    p.write_text(VTT, encoding="utf-8")
    caps = pipeline.parse_vtt(p)
    assert caps == [
        (1.0, 3.5, "هيا نلبس"),
        (3.5, 6.0, "هيا نلبس ونروح السوق"),
        (10.0, 12.0, "مرحبا"),
    ]


def test_caption_text_between_returns_overlapping_cues_only():
    caps = [(1.0, 3.5, "a"), (3.5, 6.0, "b"), (10.0, 12.0, "c")]
    assert pipeline.caption_text_between(caps, 3.0, 7.0) == "a b"
    assert pipeline.caption_text_between(caps, 7.0, 9.0) == ""


def test_word_diff_ignores_hamza_and_ta_marbuta_variants():
    only_a, only_b = pipeline.word_diff("إلى المدرسة", "الى المدرسه")
    assert only_a == [] and only_b == []
    only_a, only_b = pipeline.word_diff("ونتشخلع ونروح", "ونتأنق ونروح")
    assert only_a == ["ونتشخلع"] and only_b == ["ونتانق"]


def test_is_complete_retries_failed_videos(tmp_path):
    (tmp_path / "ok.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    (tmp_path / "dl.json").write_text(json.dumps({"status": "download_failed"}), encoding="utf-8")
    (tmp_path / "tx.json").write_text(json.dumps({"status": "transcribe_failed"}), encoding="utf-8")
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")

    assert pipeline.is_complete("ok", tmp_path) is True
    assert pipeline.is_complete("dl", tmp_path) is False
    assert pipeline.is_complete("tx", tmp_path) is False
    assert pipeline.is_complete("bad", tmp_path) is False
    assert pipeline.is_complete("missing", tmp_path) is False
