"""Pass 2: transcript -> validated tasks (pydantic), with one automatic retry.

Speed note: on Windows, decoding is launch-bound at roughly 190 ms per output token, so every token the
model writes costs real time. The model therefore returns one pipe-separated line per task (title | day | time | people | cue: day offsets
from a calendar table, a short verbatim cue instead of a full quote) and this module expands it into the
full JSON schema (ISO dates with offset, source quotes, precision) deterministically. Nested JSON arrays were
tried first: a 4-bit model unbalances the brackets about 1 note in 8, lines cannot. That also takes date
arithmetic out of the model's hands."""
from __future__ import annotations

import re
from datetime import datetime, time, timedelta

from pydantic import BaseModel, ValidationError, field_validator

from . import dates, model
from .schema import Extraction, Task

# Doubled braces: this string goes through str.format for {ref}, {weekday} and {calendar}.
SYSTEM = """You turn a transcribed voice note (Hinglish, Hindi, Marathi or English) into a to-do list.
Output format, nothing else (no JSON, no markdown, no explanations):
line 1: the language: hinglish, hindi, marathi, english or other
then one line per task:  title | day | time | people | cue
(add " | ?" at the end of a line only when you are unsure about the date or time)

- title: short imperative English sentence for a calendar.
- day: the "day N" number from the calendar below, or - if no day is given.
- time: HH:MM in 24-hour form if a clock time is spoken, else -. "subah"=morning, "dopahar"=afternoon,
  "shaam"/"sandhyakali"=evening, "raat"=night; "5 baje" with no hint: pick the most plausible and add "?".
- people: names mentioned, copied unchanged, separated by ";" (- if none). Never invent names, links or contacts.
- cue: the exact original words that give the day and time, copied verbatim (a few words), or - if none.

Rules:
- Current date/time: {ref} ({weekday}), timezone Asia/Kolkata. Calendar (use this table; never compute weekdays
  yourself; a bare weekday name means its next occurrence after today):
{calendar}
- Hindi "kal" and "parso" (Marathi "kal"/"parva") mean tomorrow OR yesterday / day-after OR day-before: use the
  verb tense (karna hai / karaycha aahe = future). Tasks are almost always future; if unsure use the future day and add "?".
- One line per distinct task; merge duplicates; skip chit-chat. If there are no tasks, output only the language line.

Examples (today is day 0 = Tuesday 2026-10-20):
Transcript: kal subah 10 baje Parth ko project ka link bhej dena, aur parso tak lab report submit karna hai
hinglish
Send project link to Parth | 1 | 10:00 | Parth | kal subah 10 baje
Submit lab report | 2 | - | - | parso tak

Transcript: उद्या संध्याकाळी सहा वाजता आईला फोन कर आणि शुक्रवारपर्यंत लाईट बिल भर
marathi
Call Mom | 1 | 18:00 | आई | उद्या संध्याकाळी सहा वाजता
Pay electricity bill | 3 | - | - | शुक्रवारपर्यंत

Transcript: Remind me to buy a birthday gift for Riya sometime, and next Monday at 9 am there is the team standup with Karan.
english
Buy a birthday gift for Riya | - | - | Riya | -
Team standup with Karan | 6 | 09:00 | Karan | next Monday at 9 am

Transcript: kal tak report bhej dena
hinglish
Send the report | 1 | - | - | kal tak | ?
"""


class CompactOut(BaseModel):
    lang: str = "unknown"
    tasks: list[list] = []

    @field_validator("tasks")
    @classmethod
    def _shape(cls, rows):
        for r in rows:
            if not (5 <= len(r) <= 6) or not isinstance(r[0], str) or not r[0].strip():
                raise ValueError(f"each task must be [title, day, time, people, cue(, true)], got {r!r}")
            if r[1] is not None and not isinstance(r[1], int):
                raise ValueError(f"day must be an integer or null, got {r[1]!r}")
            if r[2] is not None and not re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", str(r[2])):
                raise ValueError(f"time must be HH:MM or null, got {r[2]!r}")
            if not isinstance(r[3], list):
                raise ValueError(f"people must be a list, got {r[3]!r}")
        return rows


def build_messages(transcript: str, ref: datetime, error: str | None = None, prev: str | None = None):
    ref = dates.as_ist(ref)
    system = SYSTEM.format(ref=ref.isoformat(), weekday=ref.strftime("%A"), calendar=dates.calendar_table(ref))
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Transcript: {transcript}"}]
    if error:
        msgs += [{"role": "assistant", "content": prev or ""},
                 {"role": "user", "content": f"That was invalid: {error}\nReturn only the language line followed "
                                            "by the corrected pipe-separated task lines."}]
    return msgs


def parse_lines(text: str) -> dict:
    """Parse the pipe-separated output into the structure CompactOut validates. Raises ValueError on bad lines."""
    text = re.sub(r"```\w*", "", text).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        raise ValueError("empty output")
    lang = "unknown"
    if "|" not in lines[0]:
        lang = re.sub(r"^(lang(uage)?\s*[:=]\s*)", "", lines[0], flags=re.IGNORECASE).strip().lower()
        lines = lines[1:]
    rows = []
    for l in lines:
        if "|" not in l:
            raise ValueError(f"line is not 'title | day | time | people | cue': {l!r}")
        f = [x.strip() for x in l.split("|")]
        unsure = bool(f) and f[-1] == "?"
        if unsure:
            f = f[:-1]
        if len(f) < 4:
            raise ValueError(f"expected title | day | time | people | cue, got {len(f)} fields in: {l!r}")
        f += ["-"] * (5 - len(f))  # small models sometimes drop an empty trailing cue; that is harmless
        title, day, clock, people, cue = f[0], f[1], f[2], f[3], " | ".join(f[4:])
        dash = lambda v: None if v in ("", "-", "null", "none", "None") else v
        try:
            day_v = None if dash(day) is None else int(re.sub(r"^day\s*", "", day, flags=re.IGNORECASE))
        except ValueError:
            raise ValueError(f"day must be a number from the calendar or -, got {day!r} in: {l!r}") from None
        rows.append([title, day_v, dash(clock),
                     [] if dash(people) is None else [x.strip() for x in re.split(r"[;,]", people) if x.strip()],
                     "" if dash(cue) is None else cue] + ([True] if unsure else []))
    return {"lang": lang, "tasks": rows}


_SPLIT = re.compile(r"[,.;।!?]+|\s(?:और|aur|आणि|aani|ani|and|तथा|then|phir|फिर)\s", re.IGNORECASE)


_END = {"है", "हैं", "आहे", "hai", "hain", "aahe", "करना", "करा", "कर", "do", "karna", "dena"}


def _window(clause: str, cue: str) -> str:
    """Unpunctuated transcripts (common in Devanagari ASR output) can leave several tasks in one clause.
    Keep the words around the cue: back to the previous sentence-final particle, forward to the next one."""
    if len(clause) <= 60 or not cue or cue not in clause:
        return clause
    words = clause.split()
    cue_words = cue.split()
    for i in range(len(words) - len(cue_words) + 1):
        if words[i:i + len(cue_words)] == cue_words:
            start, end = i, i + len(cue_words)
            while start > 0 and start > i - 6 and words[start - 1] not in _END:
                start -= 1
            while end < len(words) and end < i + len(cue_words) + 10:
                end += 1
                if words[end - 1] in {"है", "हैं", "आहे", "hai", "hain", "aahe"}:
                    break
            return " ".join(words[start:end])
    return clause


def clause_for(transcript: str, cue: str, title: str, people: list[str]) -> str:
    """The transcript clause a task came from (shown as its source quote)."""
    clauses = [c.strip() for c in _SPLIT.split(transcript) if c and c.strip()]
    if not clauses:
        return cue or ""
    matches = [c for c in clauses if cue and cue in c]
    if matches:
        # Several tasks may share a cue like "tomorrow". Break ties using the task itself.
        terms = set(re.findall(r"\w+", " ".join([title, *people]).lower()))
        best = max(matches, key=lambda c: len(terms & set(re.findall(r"\w+", c.lower()))))
        return _window(best, cue)
    want = set(re.findall(r"\w+", " ".join([cue, title, *people]).lower()))
    best = max(clauses, key=lambda c: len(want & set(re.findall(r"\w+", c.lower()))))
    return best if want & set(re.findall(r"\w+", best.lower())) else (cue or "")


def expand(out: CompactOut, ref: datetime, transcript: str = "") -> Extraction:
    """Compact model output -> full schema (ISO dates, precision, source quotes)."""
    ref = dates.as_ist(ref)
    tasks = []
    for r in out.tasks:
        title, day, clock, people, cue = r[0].strip(), r[1], r[2], [str(p) for p in r[3]], str(r[4] or "")
        unsure = len(r) == 6 and bool(r[5])
        due, prec = None, "none"
        if day is not None:
            try:
                d = ref.date() + timedelta(days=day)
            except OverflowError as exc:
                raise ValueError(f"day offset is outside the supported date range: {day}") from exc
            if clock:
                h, m = (int(x) for x in str(clock).split(":"))
                due, prec = datetime.combine(d, time(h, m), tzinfo=dates.TZ), "datetime"
            else:
                due, prec = datetime.combine(d, time(0, 0), tzinfo=dates.TZ), "date"
        elif clock:  # a time with no day: assume today and ask the user to check
            h, m = (int(x) for x in str(clock).split(":"))
            due, prec, unsure = datetime.combine(ref.date(), time(h, m), tzinfo=dates.TZ), "datetime", True
        quote = clause_for(transcript, cue, title, people) if transcript else cue
        tasks.append(Task(title=title, due=due.isoformat() if due else None, due_precision=prec,
                          people=people, source_quote=quote, cue=cue, low_confidence=unsure))
    return Extraction(language_detected=out.lang.lower(), tasks=tasks)


def validate(raw: str) -> CompactOut:
    return CompactOut.model_validate(parse_lines(raw))


def dedupe(tasks: list[Task]) -> list[Task]:
    seen, out = set(), []
    for t in tasks:
        key = (re.sub(r"\W+", " ", t.title.lower()).strip(), (t.due or "")[:10])
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def finish(raw: str, ref: datetime, transcript: str = "") -> Extraction:
    """Validate the model's compact output and return the final Extraction (raises ValueError/ValidationError)."""
    ext = expand(validate(raw), ref, transcript)
    ext.tasks = dedupe(dates.resolve_all(ext.tasks, ref))
    return ext


def extract(transcript: str, ref: datetime, retries: int = 1) -> Extraction:
    if not transcript.strip():
        return Extraction(language_detected="unknown", tasks=[])
    err = prev = None
    for _ in range(retries + 1):
        raw = model.generate(build_messages(transcript, ref, err, prev), max_new_tokens=400)
        try:
            return finish(raw, ref, transcript)
        except (ValueError, ValidationError) as e:  # JSONDecodeError is a ValueError
            err, prev = str(e)[:400], raw
    raise RuntimeError(f"model returned an invalid task list twice: {err}")
