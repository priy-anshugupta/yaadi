"""Regression cases for voice note extraction and calendar export."""
import pytest

from yaadi import dates, export, extract
from yaadi.schema import Task

REF = dates.parse_ref("2026-10-20T15:30:00")


def test_hindi_word_fragment_does_not_override_weekday():
    for quote in ("कला की किताब शुक्रवार तक", "आजादी पर लेख शुक्रवार तक"):
        task = Task(title="Read", source_quote=quote, due="2026-10-23", due_precision="date")
        assert dates.resolve_task(task, REF).due.startswith("2026-10-23")
    assert dates._fixed_offset("आज।") == 0
    assert dates._ambiguous_offset("कल सुबह") == 1


def test_impossible_clock_is_rejected_instead_of_clamped():
    for day, clock in (("1", "24:00"), ("-", "09:60")):
        with pytest.raises(ValueError):
            extract.finish(f"english\nCall | {day} | {clock} | - | -", REF)
    assert extract.finish("english\nCall | 1 | 23:59 | - | -", REF).tasks[0].due.endswith("23:59:00+05:30")


def test_unrepresentable_day_can_be_retried():
    with pytest.raises(ValueError):
        extract.finish("english\nCall | 999999999999 | - | - | -", REF)


def test_retry_requests_the_format_that_the_parser_accepts(monkeypatch):
    calls = []

    def generate(messages, **kwargs):
        calls.append(messages)
        return "english\nBad line" if len(calls) == 1 else "english\nCall | 1 | - | - | tomorrow"

    monkeypatch.setattr(extract.model, "generate", generate)
    assert extract.extract("Call tomorrow", REF).tasks[0].title == "Call"
    instruction = calls[1][-1]["content"].lower()
    assert "pipe" in instruction and "json" not in instruction


def test_repeated_cue_uses_matching_task_clause():
    text = "Call Maya tomorrow and meet Rahul tomorrow"
    assert extract.clause_for(text, "tomorrow", "Meet Rahul", ["Rahul"]) == "meet Rahul tomorrow"


def test_calendar_escapes_windows_and_legacy_line_breaks():
    task = Task(title="Call\r\nMaya", source_quote="One\rTwo\nThree")
    calendar = export.to_ics([task])
    assert "SUMMARY:Call\\nMaya\r\n" in calendar
    assert "DESCRIPTION:Said: One\\nTwo\\nThree\r\n" in calendar
    assert "\r" not in calendar.replace("\r\n", "")
