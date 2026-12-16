"""tasks.json / tasks.md / RFC 5545 .ics export (no third-party dependency)."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .dates import parse_due
from .schema import Task

EVENT_MINUTES = 30


def _esc(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> list[str]:
    """Fold to <=75 octets per line without splitting a UTF-8 sequence."""
    b, out, first = line.encode(), [], True
    limit = 74
    while len(b) > limit:
        cut = limit
        while cut > 0 and (b[cut] & 0xC0) == 0x80:
            cut -= 1
        out.append(("" if first else " ") + b[:cut].decode())
        b, first, limit = b[cut:], False, 73
    out.append(("" if first else " ") + b.decode())
    return out


def _desc(t: Task) -> str:
    bits = []
    if t.people:
        bits.append("With: " + ", ".join(t.people))
    if t.source_quote:
        bits.append("Said: " + t.source_quote)
    if t.low_confidence:
        bits.append("(Yaadi was unsure about the date; please check.)")
    return "\n".join(bits)


def to_ics(tasks: list[Task]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Yaadi//Voice note to tasks//EN", "CALSCALE:GREGORIAN"]
    for t in tasks:
        due = parse_due(t.due) if t.due_precision != "none" else None
        head = [f"UID:{uuid.uuid4()}@yaadi.local", f"DTSTAMP:{stamp}", f"SUMMARY:{_esc(t.title)}"]
        desc = [f"DESCRIPTION:{_esc(_desc(t))}"] if _desc(t) else []
        if due is None:
            lines += ["BEGIN:VTODO", *head, *desc, "END:VTODO"]
            continue
        if t.due_precision == "datetime":
            start = due.astimezone(timezone.utc)
            when = [f"DTSTART:{start:%Y%m%dT%H%M%SZ}",
                    f"DTEND:{start + timedelta(minutes=EVENT_MINUTES):%Y%m%dT%H%M%SZ}"]
        else:
            d = due.date()
            when = [f"DTSTART;VALUE=DATE:{d:%Y%m%d}", f"DTEND;VALUE=DATE:{d + timedelta(days=1):%Y%m%d}"]
        alarm = ["BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_esc(t.title)}", "TRIGGER:-PT15M", "END:VALARM"]
        lines += ["BEGIN:VEVENT", *head, *when, *desc, *alarm, "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(f for l in lines for f in _fold(l)) + "\r\n"


def to_markdown(tasks: list[Task]) -> str:
    rows = []
    for t in tasks:
        when = f" - due {t.due}" if t.due else ""
        flag = " (check date)" if t.low_confidence else ""
        rows.append(f"- [ ] {t.title}{when}{flag}")
    return "\n".join(rows) + "\n"


def write_all(result, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "tasks.json", "ics": out / "tasks.ics", "md": out / "tasks.md"}
    paths["json"].write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["ics"].write_text(to_ics(result.tasks), encoding="utf-8", newline="")
    paths["md"].write_text(to_markdown(result.tasks), encoding="utf-8")
    return paths
