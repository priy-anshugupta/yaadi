"""Deterministic date sanity layer on top of the model's output.

The model proposes a due date; this module cross-checks it against relative words found
in the task's source quote and the reference time, and flags what stays ambiguous."""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .schema import Task

TZ = ZoneInfo("Asia/Kolkata")

# Unambiguous offsets (days from the reference date). Longest phrase wins.
FIXED = {
    2: ["day after tomorrow", "parso ke baad"],
    1: ["tomorrow", "tmrw", "उद्या", "udya"],
    0: ["today", "aaj", "आज", "tonight"],
}
# Words that mean +n or -n depending on tense: "kal", "parso", "परवा".
AMBIGUOUS = {1: ["kal", "कल"], 2: ["parso", "parson", "परसों", "परवा", "parva"]}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
# Weekday names by index (Mon=0). Roman names need word boundaries; Devanagari names take suffixes
# (शुक्रवारपर्यंत, रविवारी), so those are matched as substrings.
WEEKDAY_ROMAN = [["monday", "somvar", "somwar", "somvaar"], ["tuesday", "mangalvar", "mangalwar", "mangalvaar"],
                 ["wednesday", "budhvar", "budhwar", "budhvaar"],
                 ["thursday", "guruvar", "guruwar", "brihaspativar", "veervar"],
                 ["friday", "shukravar", "shukrawar", "shukravaar"], ["saturday", "shanivar", "shaniwar", "shanivaar"],
                 ["sunday", "ravivar", "raviwar", "itwar", "itwaar", "ravivaar"]]
# English day names the ASR may write in Devanagari ("फ्राइडे तक") are included too.
WEEKDAY_DEVA = [["सोमवार", "मंडे"], ["मंगळवार", "मंगलवार", "ट्यूसडे", "ट्यूज़डे"], ["बुधवार", "वेडनेसडे", "वेनस्डे"],
                ["गुरुवार", "गुरूवार", "बृहस्पतिवार", "वीरवार", "थर्सडे", "थर्स्डे"],
                ["शुक्रवार", "फ्राइडे", "फ्राईडे"], ["शनिवार", "सैटरडे", "सैटर्डे"], ["रविवार", "इतवार", "संडे"]]


def _has(word: str, text: str) -> bool:
    # Python's \w excludes vowel marks, so it sees कल as a whole word in कला.
    for match in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE):
        neighbours = (match.start() - 1, match.end())
        if not any(0 <= i < len(text) and unicodedata.category(text[i]).startswith("M") for i in neighbours):
            return True
    return False


def weekday_in(quote: str) -> int | None:
    for i in range(7):
        if any(_has(w, quote) for w in WEEKDAY_ROMAN[i]) or any(w in quote for w in WEEKDAY_DEVA[i]):
            return i
    return None


def calendar_table(ref: datetime, days: int = 15) -> str:
    """Day-by-day lookup for the prompt; language models are unreliable at weekday arithmetic."""
    today = as_ist(ref).date()
    rows = []
    for k in range(days):
        d = today + timedelta(days=k)
        tag = " (today)" if k == 0 else " (tomorrow)" if k == 1 else " (day after tomorrow)" if k == 2 else ""
        rows.append(f"day {k}: {d.strftime('%A')} {d.isoformat()}{tag}")
    return "\n".join(rows)


def now_ist() -> datetime:
    return datetime.now(TZ).replace(microsecond=0)


def as_ist(value: datetime) -> datetime:
    """Naive references are local wall times. Convert offset-aware instants before taking the date."""
    return value.astimezone(TZ) if value.tzinfo else value.replace(tzinfo=TZ)


def parse_ref(s: str | None) -> datetime:
    if not s:
        return now_ist()
    return as_ist(datetime.fromisoformat(s))


def parse_due(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=TZ)


def _fixed_offset(quote: str) -> int | None:
    for off, words in FIXED.items():
        if any(_has(w, quote) for w in words):
            return off
    return None


def _ambiguous_offset(quote: str) -> int | None:
    for off, words in AMBIGUOUS.items():
        if any(_has(w, quote) for w in words):
            return off
    return None


def _weekday_date(ref_date: date, name: str) -> date:
    delta = (WEEKDAYS.index(name) - ref_date.weekday()) % 7
    return ref_date + timedelta(days=delta or 7)  # same weekday spoken = next week


def _with_day(due: datetime, day: date, precision: str) -> datetime:
    clock = due.timetz() if precision == "datetime" else time(0, 0, tzinfo=TZ)
    return datetime.combine(day, clock.replace(tzinfo=TZ))


def resolve_task(t: Task, ref: datetime) -> Task:
    quote = t.cue or t.source_quote or ""  # the short cue is task-specific; the quote can span neighbours
    if t.due_precision == "none" or not t.due:
        t.due, t.due_precision = None, "none"
        return t
    due = parse_due(t.due)
    if due is None:  # model wrote something unparseable
        t.due, t.due_precision, t.low_confidence = None, "none", True
        return t

    due = due.astimezone(TZ)
    ref_date = as_ist(ref).date()

    off = _fixed_offset(quote)
    if off is not None:
        due = _with_day(due, ref_date + timedelta(days=off), t.due_precision)
    else:
        amb = _ambiguous_offset(quote)
        if amb is not None:
            future, past = ref_date + timedelta(days=amb), ref_date - timedelta(days=amb)
            if due.date() == past:
                t.low_confidence = True  # model chose "yesterday": keep, but ask the user
            elif due.date() != future:
                due = _with_day(due, future, t.due_precision)
                t.low_confidence = True
        else:
            wd = weekday_in(quote)
            if wd is not None:
                due = _with_day(due, _weekday_date(ref_date, WEEKDAYS[wd]), t.due_precision)

    if t.due_precision == "date":
        due = _with_day(due, due.date(), "date")
    if due.date() < ref_date:
        t.low_confidence = True  # a deadline in the past is almost always a mis-resolution
    t.due = due.isoformat()
    return t


def resolve_all(tasks: list[Task], ref: datetime) -> list[Task]:
    return [resolve_task(t, ref) for t in tasks]
