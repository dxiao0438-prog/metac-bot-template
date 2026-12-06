#!/usr/bin/env python3
"""Fetch public Metaculus post payloads and write backtest fixtures.

Read-only, no login, no token, no submission. Uses only the public
``/api/posts/{id}/`` endpoint (no auth required) plus resolutions verified
separately from the public question page text.

The public API does NOT expose the resolution value for resolved questions
(``resolution`` is null, aggregates are empty -- the API only returns
resolutions to accounts that forecasted the question). Resolutions are
therefore supplied on the command line with their provenance (the public
question page, verified by a text fetch) and recorded verbatim in the
fixture. Never invent a resolution: if it is not verified, omit the
question.

Usage:
  python3 fetch_fixtures.py --out questions \
      --post 46429 --resolution no --resolution-source "page" \
      --post 46770 --resolution "Chuck Schumer" --resolution-source "page" \
      --post 46466 --resolution 52983.24 --resolution-source "page"

  python3 fetch_fixtures.py --check-reresolution --questions questions
      # re-fetch stored fixtures, diff resolution / resolution_set_time
      # against the stored values; a change is a platform re-resolution
      # ("平台改判") and must be re-scored, never silently overwritten.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

API = "https://www.metaculus.com/api/posts/{post_id}/"
PAGE = "https://www.metaculus.com/questions/{post_id}/"
UA = {"User-Agent": "p007-backtest-fixture-fetch/1.0 (read-only public data)"}

# Resolutions verified from the public question page text (browser.open
# text fetch, 2026-12-07). Kept here as the single source of truth so a
# re-run reproduces the same fixtures; each fixture also records the
# provenance inline.
VERIFIED_RESOLUTIONS = {
    46429: {
        "value": "no",
        "kind": "binary",
        "page_text": "Resolved No",
        "verified_at": "2026-12-07T03:00:00Z",
    },
    46770: {
        "value": "Chuck Schumer",
        "kind": "multiple_choice",
        "page_text": "Chuck Schumer, result: Yes, Chris Van Hollen, 14.4%, Other, 3%",
        "verified_at": "2026-12-07T03:00:00Z",
    },
    46466: {
        "value": 52983.24,
        "kind": "numeric",
        "page_text": "community, 53.8k USD, result, 52.98324k USD",
        "verified_at": "2026-12-07T03:00:00Z",
    },
}

# Dated evidence, every item dated on or before the question's open time.
# Sources are public facts verifiable from the cited record; nothing dated
# after the open time is included (the harness gate enforces this again).
EVIDENCE = {
    46429: [
        {
            "id": "e1",
            "date": "2025-06-22",
            "source": "Public news record: US strikes on Fordow, Natanz and Isfahan",
            "text": "On 2025-06-22 the United States struck three Iranian nuclear sites "
                    "(Fordow, Natanz, Isfahan); Iran retaliated with limited missile fire.",
        },
        {
            "id": "e2",
            "date": "2025-06-24",
            "source": "Public news record: ceasefire ending the June 2025 Israel-Iran war",
            "text": "A ceasefire took effect on 2025-06-24, ending the 12-day direct "
                    "Israel-Iran war; no renewed US-Iran direct war followed in the "
                    "months after.",
        },
        {
            "id": "e3",
            "date": "2026-11-07",
            "source": "Question text as published (post 46429, open 2026-11-07)",
            "text": "The question asks whether the US and Iran will RETURN to war, "
                    "i.e. no direct US-Iran war was underway when the question opened.",
        },
    ],
    46770: [
        {
            "id": "e1",
            "date": "2017-01-03",
            "source": "Public record: Schumer became Senate Democratic leader in Jan 2017",
            "text": "Chuck Schumer has served as Senate Democratic leader since January "
                    "2017 and was the incumbent leader going into the 120th Congress "
                    "leadership elections.",
        },
        {
            "id": "e2",
            "date": "2024-12-03",
            "source": "Senate Democratic Caucus / Congressional Record, 2024-12-03",
            "text": "Senate Democrats unanimously re-elected Schumer leader for the "
                    "119th Congress on 2024-12-03; he faced no opposition that cycle.",
        },
        {
            "id": "e3",
            "date": "2026-11-28",
            "source": "Question text as published (post 46770, open 2026-11-28)",
            "text": "The question's options are Chuck Schumer, Chris Van Hollen and "
                    "Other: a leadership contest with a named challenger was the "
                    "published premise, not a coronation.",
        },
    ],
    46466: [
        {
            "id": "e1",
            "date": "2025-11-24",
            "source": "PNC press release, 2025-11-24 (pnc.mediaroom.com)",
            "text": "The 2025 PNC Christmas Price Index was $51,476.12 (in shops), up "
                    "4.5% year over year; the 2024 rise had been 5.4%.",
        },
        {
            "id": "e2",
            "date": "2025-11-24",
            "source": "PNC 2025 Christmas Price Index release (same release as e1)",
            "text": "The index has risen every recent year; the 2025 increase (+4.5%) "
                    "was slower than 2024 (+5.4%) but above headline CPI (+3.0%).",
        },
        {
            "id": "e3",
            "date": "2026-11-12",
            "source": "Question as published (post 46466, open 2026-11-12)",
            "text": "The question setter's range is $52,000-$59,000 (both bounds open), "
                    "i.e. the setter expected the 2026 value in the low-to-mid $50k range.",
        },
    ],
}

# Mock-LLM anchors for validation only (NOT model judgments): deterministic
# centre values the mock backend jitters around. Chosen from the pre-cutoff
# evidence above (status quo / incumbency / prior-year value + trend).
MOCK_ANCHORS = {
    46429: {"p_yes": 0.12},
    46770: {"probs": [0.70, 0.20, 0.10]},
    46466: {"median": 52900.0, "p10": 51500.0, "p90": 54800.0},
}

# Blind base rate P0 (Advice #71: estimate the blind base rate before
# reading the news). Only set where a dated source supports it; otherwise
# the harness falls back to the uniform prior and says so.
BASE_RATES = {
    46466: {
        "value": 51476.12,
        "as_of": "2025-11-24",
        "note": "Prior-year (2025) index value; the naive P0 forecast is "
                "'about the same as last year'.",
    },
}


def fetch_post(post_id: int) -> dict:
    req = urllib.request.Request(API.format(post_id=post_id), headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        if resp.status != 200:
            raise RuntimeError(f"GET {post_id} -> HTTP {resp.status}")
        return json.load(resp)


def build_fixture(post: dict, post_id: int, fetched_at: str) -> dict:
    q = post["question"]
    if (q.get("status") or "") != "resolved":
        raise ValueError(f"post {post_id}: status is {q.get('status')!r}, not resolved")
    res = VERIFIED_RESOLUTIONS.get(post_id)
    if res is None:
        raise ValueError(
            f"post {post_id}: no verified resolution on record; "
            "verify it from the public question page first, never guess"
        )
    scaling = q.get("scaling") or {}
    fixture = {
        "post_id": post_id,
        "question_id": q.get("id"),
        "type": q.get("type"),
        "title": post.get("title"),
        "resolution_criteria": q.get("resolution_criteria") or "",
        "fine_print": q.get("fine_print") or "",
        "options": q.get("options"),
        "scaling": {
            "range_min": scaling.get("range_min"),
            "range_max": scaling.get("range_max"),
            "zero_point": scaling.get("zero_point"),
            "open_lower_bound": scaling.get("open_lower_bound"),
            "open_upper_bound": scaling.get("open_upper_bound"),
            "continuous_range": scaling.get("continuous_range"),
        },
        "open_time": q.get("open_time"),
        "resolution_set_time": q.get("resolution_set_time"),
        "actual_resolve_time": q.get("actual_resolve_time"),
        "resolution": res["value"],
        "resolution_provenance": {
            "source": "Metaculus public question page text (browser.open text fetch)",
            "url": PAGE.format(post_id=post_id),
            "page_text": res["page_text"],
            "verified_at": res["verified_at"],
            "api_resolution_field": q.get("resolution"),
            "note": "Public API returns resolution=null for resolved questions; "
                    "the value above is from the public page, not the API.",
        },
        "community": None,
        "community_note": "No public community snapshot at forecast time: the public "
                          "API returns empty aggregates (history null, latest {}) for "
                          "resolved questions. Peer score is therefore reported as "
                          "unavailable for real fixtures; the peer formula is covered "
                          "by unit tests + a synthetic demo fixture.",
        "evidence": EVIDENCE.get(post_id, []),
        "mock_anchor": MOCK_ANCHORS.get(post_id),
        "base_rate": BASE_RATES.get(post_id),
        "fetched_at": fetched_at,
        "fetched_from": API.format(post_id=post_id),
        "synthetic": False,
    }
    return fixture


def resolution_changed(old_fixture: dict, new_question: dict) -> str:
    """Pure diff for the re-resolution check. Returns '' when unchanged,
    otherwise a human-readable reason (status left resolved, or the
    resolution timestamp moved). The API never returns the value itself,
    so a moved timestamp is the only public signal and triggers a manual
    page check + re-score."""
    if (new_question.get("status") or "") != "resolved":
        return f"status now {new_question.get('status')!r} (was resolved)"
    old_time = old_fixture.get("resolution_set_time")
    new_time = new_question.get("resolution_set_time")
    if new_time != old_time:
        return f"resolution_set_time changed {old_time} -> {new_time}"
    return ""


def check_reresolution(qdir: Path) -> int:
    """Re-fetch stored fixtures; report any resolution change (平台改判)."""
    changed = 0
    for path in sorted(qdir.glob("*.json")):
        fx = json.loads(path.read_text())
        if fx.get("synthetic"):
            print(f"{path.name}: synthetic, skipped")
            continue
        post = fetch_post(fx["post_id"])
        reason = resolution_changed(fx, post["question"])
        if reason:
            print(f"{path.name}: {reason} -- platform re-resolution, "
                  "re-score required")
            changed += 1
        else:
            print(f"{path.name}: unchanged "
                  f"(resolution_set_time {fx.get('resolution_set_time')})")
        # The API never returns the value itself; a changed timestamp is the
        # only signal available publicly, and it triggers a manual page check.
    return changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="questions")
    ap.add_argument("--post", type=int, action="append", required=False)
    ap.add_argument("--check-reresolution", action="store_true")
    args = ap.parse_args(argv)

    outdir = Path(args.out)
    if args.check_reresolution:
        return 1 if check_reresolution(outdir) else 0

    posts = args.post or sorted(VERIFIED_RESOLUTIONS)
    outdir.mkdir(parents=True, exist_ok=True)
    fetched_at = dt.datetime.now(dt.timezone.utc).isoformat()
    for post_id in posts:
        post = fetch_post(post_id)
        fixture = build_fixture(post, post_id, fetched_at)
        path = outdir / f"post_{post_id}.json"
        path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({fixture['type']}, open {fixture['open_time']}, "
              f"resolution {fixture['resolution']!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
