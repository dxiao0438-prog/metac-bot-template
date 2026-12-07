#!/usr/bin/env python3
"""P-007 spring backtest harness (P5, leak-free).

Mirrors the production bot pipeline in ``main.py`` (FallTemplateBot2026):
research -> forecast (per type) -> aggregate -> score, but runs fully
offline on stored fixtures with a pluggable LLM backend. The validation
backend is a deterministic mock (no real LLM, no network, $0).

Leak-free rules (metaculus-outcome-learning skill):
  * forecast_time = the question's open time by default (config-overridable
    to spot_scoring_time); EVERY evidence item and lesson must be dated on
    or before forecast_time. Post-cutoff items are excluded AND counted;
    undated items are excluded AND counted. The harness has no live-read
    path, so realtime reads are structurally 0.
  * Only questions opened on/after the model release date are scored;
    older ones are reported "尚不可回测" (not yet backtestable).
  * Truncation (clip floor) is applied ONLY to the aggregated published
    value, never to individual members (member-level clipping destroys
    the information needed to price the clip afterwards).
  * One config change = one new era; results are stored per era and
    cross-era comparison uses non-overlapping era slices.
  * Re-resolution: fixtures carry resolution_set_time; re-fetching and
    finding a changed timestamp means the platform re-resolved the
    question -> re-score, never silently overwrite (see fetch_fixtures.py).

Scoring: Metaculus spot peer = 100 * (log_score(forecast) -
log_score(community at forecast time)). The community snapshot is a
fixture input with an as-of timestamp; the public API returns empty
aggregates for resolved questions, so real fixtures carry community=None
and peer score is reported as unavailable for them. The log score (which
needs no community data) is the primary metric for the validation run,
and the peer formula itself is covered by unit tests + a synthetic demo
fixture that does carry a community snapshot.

Numeric CDF: declared percentiles (10/20/40/60/80/90) -> piecewise-linear
CDF, mixed 75/25 with a 3x-wide tail distribution (same median, 3x the
P90-P10 spread), evaluated on the question's 200-bucket continuous_range,
masses renormalised to sum 1. Log score = ln(density at the resolution).
This is the harness's own implementation of the skill's "3x-wide tail
mixture" rule, kept identical across configs so config comparison is
fair; Metaculus's server-side density construction may differ in edge
handling, so absolute numeric log scores are harness scores, not official
Metaculus scores.

Config comparison (P5): 1x1 vs 1x3, clip vs no-clip, mean vs median.
Ranking uses mean log score with a paired bootstrap against the leader;
with the tiny validation sample (n=3) the bootstrap CI is a smoke test
only and the report says so.

P7 (2026-12-07, multiple-choice parse robustness): the production parser
LLM is the weak link for multiple-choice questions (run #2: post 46770
fell back 6/6 -- the lite model copies percentages, sums != 1, and the
retry carries no error feedback). The harness mirrors the four-level
ladder: L1 primary regex parse with production validation rules (each in
[0, 1], sum in [0.99, 1.01], decimals/percentages/bare numbers accepted);
L2 deterministic regex fallback over the letter/name variant families
(mirroring forecasting-tools' extract_option_list_with_percentage_afterwards,
sum in [0.99, 1.02]); L3 one re-ask of the forecaster, format-only, with
the specific parse error fed back; L4 uniform distribution, marked
fallback, never skipped. L2/L3 rescues are scored as evidence; L4
forecasts are scored but excluded from the ranking mean and the paired
bootstrap (not evidence), and the fallback rate is a separate column.

Usage:
  python3 backtest.py --questions questions/*.json --config configs/a.json
  python3 backtest.py --questions questions/*.json --configs-dir configs --out runs
  python3 backtest.py --questions questions/*.json --config configs/a.json --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

UTC = dt.timezone.utc


def parse_time(value):
    """Parse an ISO date/datetime (or None) to an aware datetime, or None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value, tz=UTC)
    s = str(value).strip()
    if not s:
        return None
    try:
        d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            d = dt.datetime.strptime(s, "%Y-%m-%d")
        except ValueError:
            return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.astimezone(UTC)


def fmt_time(d):
    return d.astimezone(UTC).isoformat().replace("+00:00", "Z") if d else None


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

QUESTION_TYPES = ("binary", "multiple_choice", "numeric", "date", "discrete")


@dataclass
class Question:
    post_id: int
    question_id: int | None
    qtype: str
    title: str
    options: list | None
    scaling: dict
    open_time: dt.datetime
    resolution_set_time: dt.datetime | None
    resolution: object
    community: dict | None
    evidence: list = field(default_factory=list)
    mock_anchor: dict | None = None
    base_rate: dict | None = None
    synthetic: bool = False
    spot_scoring_time: dt.datetime | None = None

    @classmethod
    def from_fixture(cls, data: dict) -> "Question":
        return cls(
            post_id=data["post_id"],
            question_id=data.get("question_id"),
            qtype=data["type"],
            title=data.get("title", ""),
            options=data.get("options"),
            scaling=data.get("scaling") or {},
            open_time=parse_time(data["open_time"]),
            resolution_set_time=parse_time(data.get("resolution_set_time")),
            resolution=data.get("resolution"),
            community=data.get("community"),
            evidence=data.get("evidence") or [],
            mock_anchor=data.get("mock_anchor"),
            base_rate=data.get("base_rate"),
            synthetic=bool(data.get("synthetic")),
            spot_scoring_time=parse_time(data.get("spot_scoring_time")),
        )


@dataclass
class Config:
    name: str
    research_reports_per_question: int = 1
    predictions_per_research_report: int = 1
    aggregation: str = "mean"          # mean | median
    clip_floor: float = 0.01           # 0.0 = no clip; only on the aggregate
    third_attempt_raw: bool = False    # P1b: 3rd attempt reads raw evidence
    model: str = "gemini/gemini-3.5-flash-lite"
    model_release_date: str = "2026-07-01"
    forecast_time_mode: str = "open"   # open | spot_scoring

    @classmethod
    def from_file(cls, path: Path) -> "Config":
        return cls(**json.loads(path.read_text()))

    def canonical(self) -> dict:
        return {
            "name": self.name,
            "research_reports_per_question": self.research_reports_per_question,
            "predictions_per_research_report": self.predictions_per_research_report,
            "aggregation": self.aggregation,
            "clip_floor": self.clip_floor,
            "third_attempt_raw": self.third_attempt_raw,
            "model": self.model,
            "model_release_date": self.model_release_date,
            "forecast_time_mode": self.forecast_time_mode,
        }

    def era_id(self) -> str:
        raw = json.dumps(self.canonical(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Leakage gate
# ---------------------------------------------------------------------------

@dataclass
class AuditCounts:
    evidence_total: int = 0
    evidence_used: int = 0
    evidence_after_cutoff: int = 0
    evidence_undated: int = 0
    lessons_total: int = 0
    lessons_used: int = 0
    lessons_after_cutoff: int = 0
    lessons_undated: int = 0
    realtime_reads: int = 0  # harness has no live-read path: structurally 0

    def as_dict(self):
        return {k: getattr(self, k) for k in (
            "evidence_total", "evidence_used", "evidence_after_cutoff",
            "evidence_undated", "lessons_total", "lessons_used",
            "lessons_after_cutoff", "lessons_undated", "realtime_reads")}


def gate_items(items, forecast_time: dt.datetime, audit: AuditCounts,
               kind: str):
    """Keep only items dated on/before forecast_time; count the rest.

    kind: 'evidence' or 'lessons'. Returns the kept items (in order).
    Post-cutoff and undated items are EXCLUDED from the run and counted
    in the audit; their text is never copied into the run report.
    """
    kept = []
    for item in items or []:
        if kind == "evidence":
            audit.evidence_total += 1
        else:
            audit.lessons_total += 1
        d = parse_time(item.get("date"))
        if d is None:
            if kind == "evidence":
                audit.evidence_undated += 1
            else:
                audit.lessons_undated += 1
            continue
        if d > forecast_time:
            if kind == "evidence":
                audit.evidence_after_cutoff += 1
            else:
                audit.lessons_after_cutoff += 1
            continue
        kept.append(item)
        if kind == "evidence":
            audit.evidence_used += 1
        else:
            audit.lessons_used += 1
    return kept


def forecast_time_for(question: Question, config: Config) -> dt.datetime:
    if config.forecast_time_mode == "spot_scoring":
        if question.spot_scoring_time is not None:
            return question.spot_scoring_time
        return question.open_time + dt.timedelta(hours=24)
    return question.open_time


def backtestable(question: Question, config: Config):
    """Model-release-date rule + sanity checks. Returns (ok, reason)."""
    release = parse_time(config.model_release_date)
    if question.open_time < release:
        return False, (f"尚不可回测: opened {fmt_time(question.open_time)} before "
                       f"model release {config.model_release_date}")
    if question.qtype not in QUESTION_TYPES:
        return False, f"unsupported type {question.qtype!r} (no conditional support)"
    if question.resolution_set_time is not None and \
            question.open_time >= question.resolution_set_time:
        return False, "invalid: open_time is not before resolution_set_time"
    if question.resolution is None:
        return False, "no verified resolution on record"
    return True, ""


# ---------------------------------------------------------------------------
# Research (mirrors FallTemplateBot2026.run_research + _get_research_prompt)
# ---------------------------------------------------------------------------

def build_research(question: Question, clean_evidence, clean_lessons,
                   forecast_time: dt.datetime) -> str:
    """Research summary from leak-free evidence only, with the evidence
    cutoff written into the summary (skill: 摘要里写明证据截止日) and a
    blind base rate P0 estimated before reading the news (Advice #71)."""
    lines = [
        f"Evidence cutoff: {fmt_time(forecast_time)} "
        "(nothing dated after this was used).",
    ]
    if question.base_rate is not None:
        br = question.base_rate
        lines.append(f"Blind base rate P0 (before reading news): {br['value']} "
                     f"(as of {br['as_of']}; {br.get('note', '')})")
    else:
        if question.qtype == "binary":
            lines.append("Blind base rate P0 (before reading news): 50% "
                         "(uninformed prior; no dated base rate on record).")
        elif question.qtype == "multiple_choice":
            n = len(question.options or [])
            lines.append(f"Blind base rate P0 (before reading news): uniform "
                         f"1/{n} per option (uninformed prior).")
        else:
            lo = (question.scaling or {}).get("range_min")
            hi = (question.scaling or {}).get("range_max")
            lines.append(f"Blind base rate P0 (before reading news): midpoint "
                         f"of the setter range [{lo}, {hi}] (uninformed prior).")
    for ev in clean_evidence:
        lines.append(f"- [{ev['id']}] {ev['date']} ({ev.get('source', '')}): "
                     f"{ev['text']}")
    for ls in clean_lessons:
        lines.append(f"- [lesson {ls.get('id', '?')}] {ls['date']}: {ls['text']}")
    if not clean_evidence and not clean_lessons:
        lines.append("(No dated evidence available before the cutoff; "
                     "forecasting from the question text and the base rate.)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt builders (same shapes as main.py; "Today is" = forecast date)
# ---------------------------------------------------------------------------

def research_prompt(question: Question) -> str:
    return (
        "You are an assistant to a superforecaster.\n"
        "The superforecaster will give you a question they intend to forecast on.\n"
        "To be a great assistant, you generate a concise but detailed rundown of "
        "the most relevant news, including if the question would resolve Yes or No "
        "based on current information.\n"
        "You do not produce forecasts yourself.\n\n"
        f"Question:\n{question.title}\n\n"
        "This question's outcome will be determined by the specific criteria below:\n"
        f"{''}\n"
    )


def _bounds_messages(question: Question):
    sc = question.scaling or {}
    lo = sc.get("range_min")
    hi = sc.get("range_max")
    if question.qtype == "date":
        unit = ""
    else:
        unit = ""
    if sc.get("open_upper_bound"):
        upper = f"The question creator thinks the number is likely not higher than {hi} {unit}."
    else:
        upper = f"The outcome can not be higher than {hi} {unit}."
    if sc.get("open_lower_bound"):
        lower = f"The question creator thinks the number is likely not lower than {lo} {unit}."
    else:
        lower = f"The outcome can not be lower than {lo} {unit}."
    return upper, lower


def forecast_prompt(question: Question, research: str,
                    forecast_time: dt.datetime) -> str:
    today = forecast_time.strftime("%Y-%m-%d")
    if question.qtype == "binary":
        return (
            "You are a professional forecaster interviewing for a job.\n\n"
            f"Your interview question is:\n{question.title}\n\n"
            f"Your research assistant says:\n{research}\n\n"
            f"Today is {today}.\n\n"
            "Before answering you write:\n"
            "(a) The time left until the outcome to the question is known.\n"
            "(b) The status quo outcome if nothing changed.\n"
            "(c) A brief description of a scenario that results in a No outcome.\n"
            "(d) A brief description of a scenario that results in a Yes outcome.\n\n"
            "You write your rationale remembering that good forecasters put extra "
            "weight on the status quo outcome since the world changes slowly most "
            "of the time.\n\n"
            'The last thing you write is your final answer as: "Probability: ZZ%", 0-100'
        )
    if question.qtype == "multiple_choice":
        opts = question.options or []
        return (
            "You are a professional forecaster interviewing for a job.\n\n"
            f"Your interview question is:\n{question.title}\n\n"
            f"The options are: {opts}\n\n"
            f"Your research assistant says:\n{research}\n\n"
            f"Today is {today}.\n\n"
            "Before answering you write:\n"
            "(a) The time left until the outcome to the question is known.\n"
            "(b) The status quo outcome if nothing changed.\n"
            "(c) A description of a scenario that results in an unexpected outcome.\n\n"
            "You write your rationale remembering that (1) good forecasters put "
            "extra weight on the status quo outcome since the world changes slowly "
            "most of the time, and (2) good forecasters leave some moderate "
            "probability on most options to account for unexpected outcomes.\n\n"
            "The last thing you write is your final probabilities for the N options "
            f"in this order {opts} as:\n"
            "Option_A: Probability_A\nOption_B: Probability_B\n...\nOption_N: Probability_N\n\n"
            "Write each probability as a 0-1 decimal (not a percentage); "
            "the probabilities must sum to 1."
        )
    if question.qtype in ("numeric", "date", "discrete"):
        upper, lower = _bounds_messages(question)
        unit_note = ""
        if question.qtype == "date":
            fmt_note = ("Formatting Instructions:\n"
                        "- This is a date question, and as such, the answer must be "
                        "expressed in terms of dates.\n"
                        "- The dates must be written in the format of YYYY-MM-DD.\n"
                        "- Always start with a lower date chronologically and then "
                        "increase from there.\n")
            final_block = ('" \nPercentile 10: YYYY-MM-DD (oldest date)\n'
                           "Percentile 20: YYYY-MM-DD\nPercentile 40: YYYY-MM-DD\n"
                           "Percentile 60: YYYY-MM-DD\nPercentile 80: YYYY-MM-DD\n"
                           "Percentile 90: YYYY-MM-DD (newest date)\n\"")
        else:
            fmt_note = ("Formatting Instructions:\n"
                        "- Please notice the units requested and give your answer in "
                        "these units.\n- Never use scientific notation.\n"
                        "- Always start with a smaller number (more negative if "
                        "negative) and then increase from there. The value for "
                        "percentile 10 should always be less than the value for "
                        "percentile 20, and so on.\n")
            final_block = ('" \nPercentile 10: XX (lowest number value)\n'
                           "Percentile 20: XX\nPercentile 40: XX\nPercentile 60: XX\n"
                           "Percentile 80: XX\nPercentile 90: XX (highest number value)\n\"")
        return (
            "You are a professional forecaster interviewing for a job.\n\n"
            f"Your interview question is:\n{question.title}\n\n"
            f"Your research assistant says:\n{research}\n\n"
            f"Today is {today}.\n\n{lower}\n{upper}\n\n{fmt_note}\n"
            "Before answering you write:\n"
            "(a) The time left until the outcome to the question is known.\n"
            "(b) The outcome if nothing changed.\n"
            "(c) The outcome if the current trend continued.\n"
            "(d) The expectations of experts and markets.\n"
            "(e) A brief description of an unexpected scenario that results in a low outcome.\n"
            "(f) A brief description of an unexpected scenario that results in a high outcome.\n\n"
            "You remind yourself that good forecasters are humble and set wide 90/10 "
            "confidence intervals to account for unknown unknowns.\n\n"
            "The last thing you write is your final answer as:\n"
            f"{final_block}"
        )
    raise ValueError(f"no prompt template for type {question.qtype!r}")


# ---------------------------------------------------------------------------
# LLM backends (pluggable). Validation uses MockLlm only: deterministic
# fake responses, no network, no real model, $0.
# ---------------------------------------------------------------------------

class LlmBackend:
    """Interface a real backend must implement: invoke(prompt) -> text."""
    def invoke(self, prompt: str) -> str:
        raise NotImplementedError


def _uniform01(seed: str) -> float:
    h = hashlib.sha256(seed.encode()).hexdigest()
    return int(h[:12], 16) / float(0x1000000000000)


class MockLlm(LlmBackend):
    """Deterministic mock forecaster.

    Values are derived from sha256(question_id | config_name | attempt |
    raw_flag), jittered around the fixture's ``mock_anchor`` (a validation
    anchor chosen from the pre-cutoff evidence, NOT a model judgment).
    Same inputs -> same outputs, always. Different attempts / configs ->
    different values, so 1x3 aggregation (mean vs median) is exercisable.
    The reasoning text is emitted in exactly the format the production
    bot's prompts ask for, so the parser below runs on realistic input.
    """

    JITTER_BINARY = 0.06
    JITTER_MC = 0.40        # relative jitter on each option's anchor prob
    JITTER_NUMERIC = 0.02   # relative jitter on each percentile

    def __init__(self, question: Question, config: Config):
        self.q = question
        self.config = config

    def _seed(self, attempt: int, raw: bool) -> str:
        return (f"{self.q.post_id}|{self.config.name}|{attempt}|"
                f"{'raw' if raw else 'summary'}")

    def invoke(self, prompt: str, attempt: int = 0, raw: bool = False) -> str:
        q, anchor = self.q, self.q.mock_anchor or {}
        seed = self._seed(attempt, raw)
        if q.qtype == "binary":
            p = float(anchor.get("p_yes", 0.5))
            p += (_uniform01(seed + "|p") - 0.5) * 2 * self.JITTER_BINARY
            p = min(0.99, max(0.01, p))
            return (
                f"Reasoning: the status quo is no war; the June 2025 ceasefire "
                f"has held and nothing in the pre-cutoff evidence points to a "
                f"resumption before December. A Yes outcome would need a fresh "
                f"escalation spiral, which is possible but unlikely on this "
                f"horizon. Probability: {p * 100:.1f}%"
            )
        if q.qtype == "multiple_choice":
            probs = list(anchor.get("probs") or [1.0 / len(q.options or [1])] * len(q.options or [1]))
            out = []
            for i, (opt, base) in enumerate(zip(q.options, probs)):
                v = base * (1 + (_uniform01(f"{seed}|opt{i}") - 0.5) * self.JITTER_MC)
                out.append(max(0.01, v))
            s = sum(out)
            out = [v / s for v in out]
            lines = "\n".join(f"{opt}: {v * 100:.1f}%"
                              for opt, v in zip(q.options, out))
            return ("Reasoning: the incumbent leader is the status quo outcome; "
                    "challengers in Senate leadership races rarely win, and the "
                    "prior cycle was unanimous. Some probability is left on the "
                    "challenger and on Other for an upset.\n" + lines)
        if q.qtype in ("numeric", "date", "discrete"):
            med = float(anchor.get("median", 0.0))
            p10 = float(anchor.get("p10", med * 0.95))
            p90 = float(anchor.get("p90", med * 1.05))
            def jit(key, base):
                return base * (1 + (_uniform01(f"{seed}|{key}") - 0.5) * 2 * self.JITTER_NUMERIC)
            med_j, p10_j, p90_j = jit("med", med), jit("p10", p10), jit("p90", p90)
            if not (p10_j < med_j < p90_j):
                p10_j, med_j, p90_j = sorted([p10_j, med_j, p90_j])
            def interp(a, b, f):
                return a + (b - a) * f
            vals = {
                10: p10_j,
                20: interp(p10_j, med_j, 1 / 3),
                40: interp(p10_j, med_j, 2 / 3),
                60: interp(med_j, p90_j, 1 / 3),
                80: interp(med_j, p90_j, 2 / 3),
                90: p90_j,
            }
            if q.qtype == "date":
                lines = "\n".join(
                    f"Percentile {p}: "
                    f"{dt.datetime.fromtimestamp(v, tz=UTC).strftime('%Y-%m-%d')}"
                    for p, v in sorted(vals.items()))
            elif q.qtype == "discrete":
                lines = "\n".join(f"Percentile {p}: {round(v)}"
                                  for p, v in sorted(vals.items()))
            else:
                lines = "\n".join(f"Percentile {p}: {v:.2f}"
                                  for p, v in sorted(vals.items()))
            return ("Reasoning: the prior-year value is the anchor; the trend "
                    "is a low-single-digit rise, with wide 90/10 intervals for "
                    "unknown unknowns.\n" + lines)
        raise ValueError(f"mock has no template for type {q.qtype!r}")


# ---------------------------------------------------------------------------
# Parser (deterministic stand-in for structure_output / parser LLM)
# ---------------------------------------------------------------------------

class ParseError(Exception):
    pass


def _mc_number_to_prob(raw: str, has_percent: bool) -> float:
    """One probability token -> 0-1 float. '45%' -> 0.45; '45' -> 0.45
    (a bare number > 1 is read as a percentage -- the lite model's most
    common mistake); '0.45' -> 0.45."""
    v = float(raw)
    if has_percent:
        return v / 100.0
    return v / 100.0 if v > 1.0 else v


def _mc_regex_match_line(line: str, options):
    """Try the P7 level-2 line variants on one line. Returns
    (option_index, prob) or (None, None). Letter keys map A->0, B->1, ...;
    name keys must match an option exactly (after stripping)."""
    s = line.strip()
    if not s:
        return None, None
    # Letter forms first: they are the production prompt's format
    # (Option_A / Option A / (A) / bare A), separators ':'/'-'/'='.
    letter_patterns = [
        r"Option_([A-Za-z])\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"Option\s+([A-Za-z])\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"\(([A-Za-z])\)\s*[:=\-]?\s*([\d.]+)\s*(%)?\s*$",
        r"([A-Za-z])\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
    ]
    for pat in letter_patterns:
        m = re.match(pat, s, re.IGNORECASE)
        if m:
            idx = ord(m.group(1).upper()) - ord("A")
            if 0 <= idx < len(options or []):
                try:
                    return idx, _mc_number_to_prob(m.group(2), bool(m.group(3)))
                except ValueError:
                    return None, None
            return None, None  # letter out of range: not a valid line
    # Name forms: Option "Name" / Option 'Name' / "Name" / Option Name /
    # bare Name with ':'/'-'/'=' / bare Name with a parenthesised value.
    name_patterns = [
        r"Option\s+\"([^\"]+)\"\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"Option\s+'([^']+)'\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"\"([^\"]+)\"\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"Option\s+(.+?)\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"(.+?)\s*[:=\-]\s*([\d.]+)\s*(%)?\s*$",
        r"(.+?)\s*\(\s*([\d.]+)\s*(%)?\s*\)\s*$",
    ]
    for pat in name_patterns:
        m = re.match(pat, s)
        if m:
            name = m.group(1).strip()
            if name in (options or []):
                try:
                    return (options or []).index(name), _mc_number_to_prob(
                        m.group(2), bool(m.group(3)))
                except ValueError:
                    return None, None
            return None, None  # name-like line, but not one of our options
    return None, None


def extract_option_list_with_percentage_afterwards(text: str, options):
    """P7 level 2: deterministic regex fallback for multiple-choice output.

    Mirrors forecasting-tools'
    PredictionExtractor.extract_option_list_with_percentage_afterwards
    (idle in the 2026 template; only the 2025 template uses it). Scans
    every line with the letter/name variant families above, requires a
    complete set of options, validates each probability in [0, 1] and the
    sum in [0.99, 1.02], and normalises to sum 1. Raises ParseError with
    a specific reason when no complete valid set is found (that reason is
    fed back to the model at level 3).
    """
    found = {}
    for line in (text or "").splitlines():
        idx, prob = _mc_regex_match_line(line, options)
        if idx is None:
            continue
        if idx in found and found[idx] != prob:
            raise ParseError(
                f"regex fallback conflicting values for option {options[idx]}")
        found[idx] = prob
    if len(found) != len(options or []):
        raise ParseError(
            f"regex fallback parsed {len(found)}/{len(options or [])} options")
    vals = [found[i] for i in range(len(options or []))]
    if any(v < 0.0 or v > 1.0 for v in vals):
        raise ParseError(f"regex fallback probability out of range: {vals}")
    s = sum(vals)
    if s <= 0:
        raise ParseError("regex fallback probabilities sum to 0")
    if not (0.99 <= s <= 1.02):
        raise ParseError(
            f"regex fallback probabilities sum to {s:.3f}, must be in [0.99, 1.02]")
    return [v / s for v in vals]


# P7 level 3: the re-ask uses a fresh attempt index so the mock backend
# (seeded on attempt) stays deterministic and the re-ask output differs
# from the failed attempt's output.
P7_REASK_ATTEMPT_OFFSET = 1000


def _mc_reask_prompt(question: Question, error: str) -> str:
    """Level-3 re-ask: format only, no reasoning, plus the specific error
    from the failed parse (the production retry's missing feedback)."""
    opts = question.options or []
    lines = "\n".join(f"{o}: <number 0-100>" for o in opts)
    return (
        "You are a professional forecaster interviewing for a job.\n\n"
        f"Your interview question is:\n{question.title}\n\n"
        "Your previous answer could not be parsed as probabilities "
        f"({error}). Output ONLY the final probabilities, one per line, "
        "no other text, in exactly this format:\n"
        f"{lines}"
    )


def _parse_mc_with_ladder(text, question, backend, attempt: int, raw: bool):
    """P7 ladder for one multiple-choice attempt. Returns
    (probs, level, note). Level 1 = primary parse; 2 = regex fallback;
    3 = re-ask with error feedback (parsed with level 1, then level 2).
    Raises ParseError when all three levels fail (caller decides level 4)."""
    try:
        return parse_forecast(text, question), 1, ""
    except ParseError as exc:
        err1 = str(exc)
    try:
        probs = extract_option_list_with_percentage_afterwards(
            text, question.options)
        return probs, 2, f"primary parse failed ({err1}); regex fallback rescued"
    except ParseError as exc:
        err2 = str(exc)
    reask = _mc_reask_prompt(question, err2)
    try:
        new_text = backend.invoke(
            reask, attempt=attempt + P7_REASK_ATTEMPT_OFFSET, raw=raw)
    except ValueError as exc:
        raise ParseError(f"re-ask call failed: {exc}")
    try:
        return parse_forecast(new_text, question), 3, \
            f"primary+regex failed ({err2}); re-ask rescued"
    except ParseError:
        pass
    try:
        probs = extract_option_list_with_percentage_afterwards(
            new_text, question.options)
        return probs, 3, \
            f"primary+regex failed ({err2}); re-ask + regex rescued"
    except ParseError as exc:
        raise ParseError(f"re-ask also unparsable: {exc}")


def parse_forecast(text: str, question: Question):
    """Extract the forecast value from the model's final-answer lines.

    Mirrors what the production parser LLM is asked to do; a missing or
    malformed final answer is a fallback (the question is marked, not
    guessed). Returns the parsed value:
      binary -> float in (0,1); multiple_choice -> list[float] summing to 1;
      numeric/date/discrete -> dict {percentile: value}.
    """
    if question.qtype == "binary":
        m = re.findall(r"Probability:\s*([\d.]+)\s*%", text)
        if not m:
            raise ParseError("no 'Probability: ZZ%' line")
        p = float(m[-1]) / 100.0
        if not (0.0 < p < 1.0):
            raise ParseError(f"probability out of range: {p}")
        return p
    if question.qtype == "multiple_choice":
        found = {}
        for line in text.splitlines():
            m = re.match(r"\s*(.+?):\s*([\d.]+)\s*(%)?\s*$", line)
            if m and m.group(1).strip() in (question.options or []):
                found[m.group(1).strip()] = _mc_number_to_prob(
                    m.group(2), bool(m.group(3)))
        if set(found) != set(question.options or []):
            raise ParseError(f"options parsed {sorted(found)} != {question.options}")
        s = sum(found.values())
        if s <= 0:
            raise ParseError("probabilities sum to 0")
        # Production parser rule (pydantic): each in [0, 1], sum in [0.99, 1.01].
        if any(v < 0.0 or v > 1.0 for v in found.values()):
            raise ParseError(f"probability out of range: {sorted(found.values())}")
        if not (0.99 <= s <= 1.01):
            raise ParseError(
                f"probabilities sum to {s:.3f}, must be in [0.99, 1.01]")
        return [found[o] / s for o in question.options]
    if question.qtype in ("numeric", "date", "discrete"):
        vals = {}
        for m in re.finditer(r"Percentile\s+(\d+):\s*([-\d.,]+|[0-9]{4}-[0-9]{2}-[0-9]{2})", text):
            p, raw = int(m.group(1)), m.group(2).strip()
            if question.qtype == "date":
                d = parse_time(raw)
                if d is None:
                    raise ParseError(f"unparsable date percentile {p}: {raw!r}")
                vals[p] = d.timestamp()
            else:
                try:
                    vals[p] = float(raw.replace(",", ""))
                except ValueError:
                    raise ParseError(f"unparsable numeric percentile {p}: {raw!r}")
        if set(vals) != {10, 20, 40, 60, 80, 90}:
            raise ParseError(f"percentiles parsed {sorted(vals)} != [10,20,40,60,80,90]")
        ordered = [vals[p] for p in (10, 20, 40, 60, 80, 90)]
        if any(b <= a for a, b in zip(ordered, ordered[1:])):
            raise ParseError("percentiles are not strictly increasing")
        return vals
    raise ValueError(f"no parser for type {question.qtype!r}")


# ---------------------------------------------------------------------------
# Aggregation (mean / median; clip ONLY on the aggregate)
# ---------------------------------------------------------------------------

def _aggregate_values(values, method: str):
    if method == "mean":
        return sum(values) / len(values)
    if method == "median":
        s = sorted(values)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    raise ValueError(f"unknown aggregation {method!r}")


def clip_prob(p: float, floor: float) -> float:
    """Clip a single probability to [floor, 1-floor]; floor 0 = no clip."""
    if floor <= 0:
        return p
    return min(1.0 - floor, max(floor, p))


def aggregate(predictions, question: Question, config: Config):
    """Aggregate the per-attempt predictions.

    Truncation is applied ONLY here, to the aggregated value -- never to
    the members (see module docstring). Returns (value, members_kept_raw).
    """
    method = config.aggregation
    floor = config.clip_floor
    if question.qtype == "binary":
        agg = _aggregate_values(predictions, method)
        return clip_prob(agg, floor), list(predictions)
    if question.qtype == "multiple_choice":
        agg = [_aggregate_values([p[i] for p in predictions], method)
               for i in range(len(question.options))]
        agg = [clip_prob(v, floor) for v in agg]
        s = sum(agg)
        agg = [v / s for v in agg]
        return agg, [list(p) for p in predictions]
    if question.qtype in ("numeric", "date", "discrete"):
        agg = {p: _aggregate_values([pred[p] for pred in predictions], method)
               for p in (10, 20, 40, 60, 80, 90)}
        ordered = [agg[p] for p in (10, 20, 40, 60, 80, 90)]
        if any(b <= a for a, b in zip(ordered, ordered[1:])):
            # keep the CDF valid: sort the aggregated percentiles
            srt = sorted(ordered)
            agg = dict(zip((10, 20, 40, 60, 80, 90), srt))
        return agg, [dict(p) for p in predictions]
    raise ValueError(f"no aggregation for type {question.qtype!r}")


# ---------------------------------------------------------------------------
# Numeric CDF (percentiles -> density) and scoring
# ---------------------------------------------------------------------------

def _cdf_from_percentiles(percentiles: dict, xs):
    """Piecewise-linear CDF through the declared percentiles, evaluated at
    points xs (same axis units). Linear extrapolation beyond P10/P90 using
    the end slopes, clamped to [0, 1]."""
    pts = sorted((float(v), p / 100.0) for p, v in percentiles.items())
    out = []
    for x in xs:
        if x <= pts[0][0]:
            # extrapolate below P10 with the P10-P20 slope
            (x0, y0), (x1, y1) = pts[0], pts[1]
            slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
            out.append(min(1.0, max(0.0, y0 + slope * (x - x0))))
        elif x >= pts[-1][0]:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
            out.append(min(1.0, max(0.0, y1 + slope * (x - x1))))
        else:
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                if x0 <= x <= x1:
                    f = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
                    out.append(y0 + f * (y1 - y0))
                    break
    return out


def _wide_percentiles(percentiles: dict, factor: float = 3.0) -> dict:
    """Same median, ``factor``x the P90-P10 spread (the 3x-wide tail)."""
    med = (percentiles[40] + percentiles[60]) / 2
    return {p: med + (v - med) * factor for p, v in percentiles.items()}


def numeric_density(percentiles: dict, question: Question):
    """Density of the forecast distribution at the resolution value.

    Builds the CDF on the question's continuous_range buckets (the same
    200-bucket discretisation Metaculus uses), mixes 75% main + 25% 3x-wide
    tail, renormalises bucket masses to sum 1. Returns
    (density, bucket_index, cdf_ok). Density is per unit of the question
    axis (per USD, per timestamp-second for dates, log units for log-scale).
    """
    sc = question.scaling or {}
    buckets = sc.get("continuous_range")
    if not buckets:
        raise ValueError("numeric question has no continuous_range")
    edges = [float(b) for b in buckets]
    zero_point = sc.get("zero_point")
    log_scale = zero_point is not None

    def to_axis(v: float) -> float:
        if log_scale:
            if v - zero_point <= 0:
                raise ValueError("value at/below zero_point on a log-scale question")
            return math.log10(v - zero_point)
        return float(v)

    axis_edges = [to_axis(e) for e in edges]
    pct_axis = {p: to_axis(float(v)) for p, v in percentiles.items()}
    wide_axis = _wide_percentiles(pct_axis, 3.0)
    # CDF evaluated at bucket edges; bucket mass = CDF step.
    cdf_main = _cdf_from_percentiles(pct_axis, axis_edges)
    cdf_wide = _cdf_from_percentiles(wide_axis, axis_edges)
    masses = []
    for i in range(len(axis_edges) - 1):
        m = 0.75 * (cdf_main[i + 1] - cdf_main[i]) + \
            0.25 * (cdf_wide[i + 1] - cdf_wide[i])
        masses.append(max(0.0, m))
    total = sum(masses)
    if total <= 0:
        raise ValueError("CDF construction produced zero total mass")
    masses = [m / total for m in masses]
    # Resolution bucket.
    res = question.resolution
    if question.qtype == "date":
        res_v = parse_time(res)
        res_v = res_v.timestamp() if res_v is not None else float(res)
    else:
        res_v = float(res)
    res_axis = to_axis(res_v)
    idx = None
    for i in range(len(axis_edges) - 1):
        if axis_edges[i] <= res_axis < axis_edges[i + 1]:
            idx = i
            break
    if idx is None:
        # Resolution outside the bucket range (possible with open bounds):
        # use the nearest edge bucket and say so.
        idx = 0 if res_axis < axis_edges[0] else len(masses) - 1
    width = axis_edges[idx + 1] - axis_edges[idx]
    density = masses[idx] / width if width > 0 else 0.0
    cdf_ok = all(m >= 0 for m in masses) and abs(sum(masses) - 1.0) < 1e-9
    return density, idx, cdf_ok


def _safe_log(p: float) -> float:
    return math.log(max(p, 1e-12))


def score(question: Question, forecast):
    """Return {log_score, brier, peer_score, detail}.

    log_score: binary ln(p_resolved); MC ln(p_correct option);
    numeric/date/discrete ln(density at resolution).
    peer_score: 100 * (log_score - log_score(community)); None when the
    fixture carries no community snapshot at forecast time.
    """
    qtype = question.qtype
    if qtype == "binary":
        p_yes = float(forecast)
        outcome_yes = str(question.resolution).lower() in ("yes", "true", "1")
        p_res = p_yes if outcome_yes else 1.0 - p_yes
        ls = _safe_log(p_res)
        brier = (p_yes - (1.0 if outcome_yes else 0.0)) ** 2
        peer = None
        if question.community is not None:
            cp = float(question.community["values"][0])
            cp_res = cp if outcome_yes else 1.0 - cp
            peer = 100.0 * (ls - _safe_log(cp_res))
        return {"log_score": ls, "brier": brier, "peer_score": peer,
                "detail": {"p_yes": p_yes, "outcome_yes": outcome_yes}}
    if qtype == "multiple_choice":
        probs = [float(v) for v in forecast]
        idx = (question.options or []).index(question.resolution)
        ls = _safe_log(probs[idx])
        onehot = [1.0 if i == idx else 0.0 for i in range(len(probs))]
        brier = sum((p - y) ** 2 for p, y in zip(probs, onehot))
        peer = None
        if question.community is not None:
            cp = [float(v) for v in question.community["values"]]
            peer = 100.0 * (ls - _safe_log(cp[idx]))
        return {"log_score": ls, "brier": brier, "peer_score": peer,
                "detail": {"probs": probs, "resolved_index": idx}}
    if qtype in ("numeric", "date", "discrete"):
        density, bucket_idx, cdf_ok = numeric_density(forecast, question)
        ls = _safe_log(density)
        peer = None
        if question.community is not None:
            # community density at the resolution, from the fixture's
            # community percentile distribution, same machinery.
            cdensity, _, _ = numeric_density(
                {int(k): float(v) for k, v in question.community["values"].items()},
                question)
            peer = 100.0 * (ls - _safe_log(cdensity))
        return {"log_score": ls, "brier": None, "peer_score": peer,
                "detail": {"density": density, "bucket": bucket_idx,
                           "cdf_ok": cdf_ok}}
    raise ValueError(f"no scorer for type {qtype!r}")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_question(question: Question, config: Config, backend, lessons=None):
    """Forecast + score one question. Returns a result dict (never raises
    for a single question: failures become fallbacks / exclusions)."""
    result = {
        "post_id": question.post_id,
        "question_id": question.question_id,
        "type": question.qtype,
        "title": question.title,
        "synthetic": question.synthetic,
        "status": None,
        "audit": None,
        "forecast_time": None,
        "members": None,
        "forecast": None,
        "score": None,
        "fallback": False,
        "parse_levels": None,  # P7: ladder level per member (1/2/3; 4 = uniform)
        "p7_level": 1,         # P7: worst ladder level used (1 = clean)
        "note": "",
    }
    ok, reason = backtestable(question, config)
    if not ok:
        result["status"] = "not_backtestable"
        result["note"] = reason
        return result
    ftime = forecast_time_for(question, config)
    result["forecast_time"] = fmt_time(ftime)
    audit = AuditCounts()
    clean_ev = gate_items(question.evidence, ftime, audit, "evidence")
    clean_ls = gate_items(lessons or [], ftime, audit, "lessons")
    result["audit"] = audit.as_dict()
    if audit.evidence_after_cutoff or audit.evidence_undated or \
            audit.lessons_after_cutoff or audit.lessons_undated:
        result["note"] = "leakage items excluded (see audit counts)"
    research = build_research(question, clean_ev, clean_ls, ftime)
    n_pred = config.research_reports_per_question * \
        config.predictions_per_research_report
    predictions = []
    levels = []
    ladder_notes = []
    for attempt in range(n_pred):
        raw = bool(config.third_attempt_raw and attempt == 2)
        prompt = forecast_prompt(question, research, ftime)
        if raw:
            # P1b: the 3rd attempt reads the raw evidence, not the summary.
            raw_text = "\n".join(
                f"- [{ev['id']}] {ev['date']}: {ev['text']}" for ev in clean_ev)
            prompt = prompt.replace(research, raw_text or research)
        try:
            text = backend.invoke(prompt, attempt=attempt, raw=raw)
        except ValueError as exc:
            result["fallback"] = True
            result["note"] = (result["note"] + f" | attempt {attempt} "
                              f"backend error: {exc}").strip(" |")
            return result
        if question.qtype == "multiple_choice":
            # P7 ladder (levels 1-3) per attempt; a failed attempt no longer
            # aborts the question -- later attempts still run (run #2's
            # "attempt 0即返回" was part of the failure). Level 4 below.
            try:
                pred, level, note = _parse_mc_with_ladder(
                    text, question, backend, attempt, raw)
            except ParseError as exc:
                ladder_notes.append(f"attempt {attempt} ladder failed: {exc}")
                continue
            predictions.append(pred)
            levels.append(level)
            if note:
                ladder_notes.append(f"attempt {attempt}: {note}")
        else:
            try:
                predictions.append(parse_forecast(text, question))
                levels.append(1)
            except (ParseError, ValueError) as exc:
                result["fallback"] = True
                result["note"] = (result["note"] + f" | attempt {attempt} "
                                  f"fallback: {exc}").strip(" |")
                return result
    if not predictions:
        # P7 level 4 (multiple_choice only; binary/numeric return above on
        # parse failure): uniform distribution, marked fallback, never
        # skipped. It is scored, but excluded from ranking evidence (below).
        n = len(question.options or [])
        predictions = [[1.0 / n] * n]
        levels = [4]
        result["fallback"] = True
        ladder_notes.append("all attempts failed the P7 ladder; uniform fallback")
    result["parse_levels"] = levels
    result["p7_level"] = max(levels)
    if ladder_notes:
        result["note"] = (result["note"] + " | " + "; ".join(ladder_notes)).strip(" |")
    forecast, members = aggregate(predictions, question, config)
    result["members"] = members
    result["forecast"] = forecast
    try:
        result["score"] = score(question, forecast)
    except (ValueError, ZeroDivisionError) as exc:
        result["fallback"] = True
        result["note"] = (result["note"] + f" | scoring failed: {exc}").strip(" |")
        return result
    result["status"] = "scored"
    return result


def paired_bootstrap(results_by_config, leader_name, n_boot=2000, seed=20261207):
    """Paired bootstrap of mean-log-score difference vs the leader.

    Resamples questions with replacement (paired across configs) and
    recomputes the mean difference each time. With n=3 the CI is a smoke
    test only -- the report says so.
    """
    names = list(results_by_config)
    per_q = {}
    for name in names:
        # P7: L4 uniform-fallback forecasts are scored but are NOT evidence
        # for the winning config, so they never enter the paired comparison.
        per_q[name] = {r["post_id"]: r["score"]["log_score"]
                       for r in results_by_config[name]
                       if r["status"] == "scored" and r["score"] is not None
                       and not r["fallback"]}
    shared = sorted(set.intersection(*[set(per_q[n]) for n in names])) if names else []
    rng = random.Random(seed)
    out = {}
    for name in names:
        if name == leader_name:
            continue
        diffs = []
        for _ in range(n_boot):
            sample = [rng.choice(shared) for _ in shared]
            d = sum(per_q[name][q] - per_q[leader_name][q] for q in sample) / len(sample)
            diffs.append(d)
        diffs.sort()
        lo = diffs[int(0.025 * n_boot)]
        hi = diffs[int(0.975 * n_boot)]
        mean_diff = sum(per_q[name][q] - per_q[leader_name][q] for q in shared) / len(shared)
        out[name] = {"mean_diff_vs_leader": mean_diff, "ci95": [lo, hi],
                     "n_shared": len(shared)}
    return out


def build_ranking(results_by_config, configs):
    """Ranking table (one row per config).

    mean_log_score is over evidence only: scored results that are NOT
    L4 uniform fallbacks. L4 forecasts are scored (never skipped) but are
    not evidence for the winning config; n_p7_rescued counts results
    rescued at ladder levels 2/3.
    """
    ranking = []
    for config in configs:
        scored = [r for r in results_by_config[config.name]
                  if r["status"] == "scored"]
        evidence = [r for r in scored if not r["fallback"]]
        mean_ls = (sum(r["score"]["log_score"] for r in evidence) / len(evidence)
                   if evidence else None)
        fallbacks = sum(1 for r in results_by_config[config.name]
                        if r["fallback"])
        rescued = sum(1 for r in results_by_config[config.name]
                      if (r.get("p7_level") or 1) in (2, 3))
        ranking.append({
            "config": config.name, "era": config.era_id(),
            "n_scored": len(scored),
            "n_evidence": len(evidence),
            "n_fallback": fallbacks,
            "n_p7_rescued": rescued,
            "mean_log_score": mean_ls,
            "mean_peer_score": None,  # needs community snapshots; see README
        })
    return ranking


def run_backtest(questions, configs, outdir: Path, lessons=None,
                 dry_run=False, backend_name: str = "mock", gemini=None):
    """Run every config on every question; write the run record.

    backend_name "mock" (default) builds a fresh MockLlm per question
    exactly as before. "gemini" reuses one shared GeminiBackend instance
    (real model, free tier, rate-limited); pass it as `gemini`.
    """
    run_id = dt.datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    results_by_config = {}
    for config in configs:
        era = config.era_id()
        results = []
        for q in questions:
            if backend_name == "gemini":
                if gemini is None:
                    raise ValueError("backend 'gemini' needs a backend instance")
                backend = gemini
            else:
                backend = MockLlm(q, config)
            results.append(run_question(q, config, backend, lessons))
        results_by_config[config.name] = results
        if dry_run:
            continue
        rdir = outdir / era / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / f"{config.name}.json").write_text(
            json.dumps({"config": config.canonical(), "era": era,
                        "run_id": run_id, "results": results},
                       indent=2, ensure_ascii=False, default=str) + "\n")
    # Ranking: mean log score over scored questions (peer score is
    # unavailable for real fixtures, so it cannot rank them).
    ranking = build_ranking(results_by_config, configs)
    ranked = sorted([r for r in ranking if r["mean_log_score"] is not None],
                    key=lambda r: r["mean_log_score"], reverse=True)
    leader = ranked[0]["config"] if ranked else None
    boot = paired_bootstrap(results_by_config, leader) if leader else {}
    # Leakage totals across all configs/questions.
    leak_totals = {"evidence_after_cutoff": 0, "evidence_undated": 0,
                   "lessons_after_cutoff": 0, "lessons_undated": 0,
                   "realtime_reads": 0}
    for results in results_by_config.values():
        for r in results:
            a = r.get("audit") or {}
            for k in leak_totals:
                leak_totals[k] += a.get(k, 0)
    record = {
        "run_id": run_id,
        "backend": backend_name,
        "ranking": ranking,
        "leader": leader,
        "bootstrap_vs_leader": boot,
        "leakage_totals": leak_totals,
        "n_questions": len(questions),
        "note": "n=3 validation sample: ranking is a plumbing smoke test, "
                "not evidence that any config is better. Mean peer score is "
                "not computed: real fixtures carry no community snapshot at "
                "forecast time (public API returns empty aggregates for "
                "resolved questions). P7: L4 uniform-fallback forecasts are "
                "scored but excluded from the ranking mean and the bootstrap "
                "(not evidence); fallback rate and P7 rescues are separate "
                "columns.",
    }
    if not dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        with (outdir / "ledger.jsonl").open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        summary = render_summary(record, results_by_config)
        (outdir / f"summary_{run_id}.md").write_text(summary)
    return record, results_by_config


def render_summary(record, results_by_config) -> str:
    lines = [f"# Backtest run {record['run_id']}", "",
             f"Backend: {record.get('backend', 'mock')}",
             f"Questions: {record['n_questions']} | "
             f"Leader (mean log score): {record['leader']}", "",
             "## Ranking (mean log score over evidence only -- L4 uniform "
             "fallbacks are scored but excluded; higher is better)",
             "| config | era | scored | evidence | fallbacks | p7 rescued | mean log score |",
             "|---|---|---|---|---|---|---|"]
    for r in record["ranking"]:
        mls = f"{r['mean_log_score']:.4f}" if r["mean_log_score"] is not None else "n/a"
        lines.append(f"| {r['config']} | {r['era']} | {r['n_scored']} | "
                     f"{r['n_evidence']} | {r['n_fallback']} | "
                     f"{r['n_p7_rescued']} | {mls} |")
    lines += ["", "## Bootstrap vs leader (paired, 2000 resamples)",
              "n=3: confidence intervals are a smoke test only.",
              "| config | mean diff vs leader | 95% CI |",
              "|---|---|---|"]
    for name, b in record["bootstrap_vs_leader"].items():
        lines.append(f"| {name} | {b['mean_diff_vs_leader']:.4f} | "
                     f"[{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}] |")
    lines += ["", "## Leakage audit totals (all configs x questions)",
              f"evidence after cutoff: {record['leakage_totals']['evidence_after_cutoff']} | "
              f"undated evidence: {record['leakage_totals']['evidence_undated']} | "
              f"lessons after cutoff: {record['leakage_totals']['lessons_after_cutoff']} | "
              f"undated lessons: {record['leakage_totals']['lessons_undated']} | "
              f"realtime reads: {record['leakage_totals']['realtime_reads']} (harness has no live-read path)",
              "",
              "## Per-question detail"]
    for name, results in results_by_config.items():
        lines.append(f"### {name}")
        for r in results:
            sc = r.get("score") or {}
            ls = sc.get("log_score")
            peer = sc.get("peer_score")
            lines.append(
                f"- post {r['post_id']} ({r['type']}): {r['status']}"
                + (f", log_score={ls:.4f}" if ls is not None else "")
                + (f", peer={peer:.2f}" if peer is not None else ", peer=n/a")
                + (f", fallback" if r["fallback"] else "")
                + (f", p7=L{r['p7_level']}" if (r.get("p7_level") or 1) > 1 else "")
                + (f" -- {r['note']}" if r.get("note") else ""))
    lines.append("")
    lines.append(record["note"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P-007 leak-free backtest harness")
    ap.add_argument("--questions", nargs="+", required=True,
                    help="fixture JSON files")
    ap.add_argument("--config", action="append", default=[],
                    help="config JSON file (repeatable)")
    ap.add_argument("--configs-dir", help="run every config in this directory")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute only; write no run record or ledger")
    ap.add_argument("--backend", choices=("mock", "gemini"), default="mock",
                    help="LLM backend: mock (default, deterministic, $0, "
                    "offline) or gemini (real gemini-3.5-flash-lite, free "
                    "tier, needs GEMINI_API_KEY in the environment)")
    args = ap.parse_args(argv)

    questions = [Question.from_fixture(json.loads(Path(p).read_text()))
                 for p in args.questions]
    cfg_paths = [Path(p) for p in args.config]
    if args.configs_dir:
        cfg_paths += sorted(Path(args.configs_dir).glob("*.json"))
    if not cfg_paths:
        print("no configs given (--config or --configs-dir)", file=sys.stderr)
        return 2
    configs = [Config.from_file(p) for p in cfg_paths]

    gemini = None
    if args.backend == "gemini":
        from gemini_backend import GeminiBackend
        gemini = GeminiBackend()  # reads GEMINI_API_KEY from the environment
    record, results = run_backtest(questions, configs, Path(args.out),
                                   dry_run=args.dry_run,
                                   backend_name=args.backend, gemini=gemini)
    print(render_summary(record, results))
    if args.dry_run:
        print("\n(dry run: nothing written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
