#!/usr/bin/env python3
"""Pull the bot's own forecasts + community snapshots for peer scoring.

GM decision 2026-12-07 04:51: peer scores come from "the account that
already forecast" -- no new benchmarking-tier application. This script is
that route, run inside the GHA validation workflow (or by hand):

  METACULUS_TOKEN=<from the environment only> python3 peer_fetch.py --out peer_out

What it does (read-only GET, never posts/forecasts/comments):
  1. GET /api/questions/bulk-forecast-read/?project=bot-testing-area
     (proven in #35: returns the bot's forecasts) -- the authoritative
     list of questions the bot has forecast on.
  2. GET /api/posts/?project=32977&with_cp=true (paginated, HARD CAPPED:
     at most 5 pages / 270 s wall clock -- the public API ignores the
     project filter, so an uncapped scan walks the whole global feed;
     GHA run #1 did exactly that for 30+ min with zero output and was
     cancelled at the job timeout) -- community prediction + my_forecasts
     per post. Falls back to an unfiltered feed + local project filtering
     if the project filter is rejected (same caps apply).
  3. For each RESOLVED question the bot forecast on (max 12 detail
     fetches per run, 2 s pacing, whole run stops on 429):
     GET /api/posts/{post_id}/?with_cp=true -- full subquestion CP
     (the feed only carries CP for the top 3 subquestions of a group).
  4. Writes peer_snapshots.json + peer_report.md into --out.

What it extracts per resolved question:
  * resolution (the API returns it for questions you forecast on),
  * the bot's forecast value + timestamp (my_forecasts / bulk read),
  * the community prediction AT the bot's forecast time, taken from the
    CP history interval that contains the forecast timestamp.
  * platform score_data, if the API returns it.

Hard rule -- no fabricated CP: if the CP history is absent (the public
fetches show history=null with only `latest` present), the snapshot is
recorded as cp_at_forecast=None / cp_source="history_unavailable".
The CURRENT `latest` CP is NEVER substituted as the forecast-time CP --
that would leak post-forecast information into the baseline. A question
without a forecast-time CP keeps peer=n/a in the harness.

Exit codes: 0 = handled outcome (including "0 resolved questions found",
which is a real answer, not an error); 2 = hard failure (no token,
401/403, network down, unparseable bulk response).

The token is read from METACULUS_TOKEN only. It is sent as an
``Authorization: Token ...`` header, never printed, never written to
any output file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import urllib.parse

API_BASE = "https://www.metaculus.com/api"
PROJECT_SLUG = "bot-testing-area"
PROJECT_ID = 32977
MAX_DETAIL_FETCHES = 12   # skill rule: at most 12 questions per round
PACING_S = 2.0            # skill rule: uniform 2 s pacing
MAX_FEED_PAGES = 5        # hard cap: feed scan stops after 5 pages.
                          # Run #1 (GHA 2026-12-07) paginated the whole
                          # global feed for 30+ min: the public API
                          # ignores the project filter, so the scan never
                          # reached the old ">500 matches" stop.
FEED_WALLCLOCK_S = 270.0  # hard cap: whole peer step budget, seconds.
                          # Worst case ~= budget + one in-flight request
                          # (30 s timeout) ~= 5 min; the workflow peer
                          # step has its own 10 min timeout as backstop.
UA = {"User-Agent": "P-007-backtest-peer-fetch/1.0"}


class PeerFetchError(Exception):
    pass


class Client:
    """Authenticated read-only Metaculus client with 2 s pacing."""

    def __init__(self, token: str):
        self.token = token
        self._last_at: float | None = None
        self.requests = 0

    def _pace(self):
        if self._last_at is not None:
            wait = PACING_S - (time.monotonic() - self._last_at)
            if wait > 0:
                time.sleep(wait)

    def get(self, path: str, params: dict | None = None) -> dict:
        url = API_BASE + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(
            url, headers={**UA, "Authorization": f"Token {self.token}"})
        self._pace()
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._last_at = time.monotonic()
                self.requests += 1
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            self._last_at = time.monotonic()
            self.requests += 1
            if exc.code == 429:
                raise PeerFetchError(
                    "HTTP 429: whole run stops (skill rule: one shared "
                    "retry budget, no unlimited retries)") from exc
            if exc.code in (401, 403):
                raise PeerFetchError(
                    f"HTTP {exc.code}: token rejected -- check that "
                    "METACULUS_TOKEN belongs to the bot account") from exc
            raise PeerFetchError(f"HTTP {exc.code} on {path}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PeerFetchError(f"network failure on {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Extraction (pure functions -- unit-tested with canned payloads)
# ---------------------------------------------------------------------------

def extract_my_forecasts(bulk_payload: dict) -> dict:
    """question_id -> list of the bot's forecast records (best effort).

    bulk-forecast-read returns one record per question the account has
    forecast on. Field names have varied across API versions, so accept
    the common shapes and keep the raw record alongside.
    """
    out: dict[int, list] = {}
    records = bulk_payload.get("results") or bulk_payload.get("forecasts") \
        or (bulk_payload if isinstance(bulk_payload, list) else [])
    if isinstance(records, dict):
        records = [records]
    for rec in records:
        if not isinstance(rec, dict):
            continue
        qid = rec.get("question_id")
        if qid is None:
            q = rec.get("question")
            if isinstance(q, dict):
                qid = q.get("id")
            elif isinstance(q, int):
                qid = q
        if qid is None:
            continue
        out.setdefault(int(qid), []).append(rec)
    return out


def cp_values_for_type(qtype: str, forecast_values, buckets):
    """Convert a CP snapshot (forecast_values over bucket edges) into the
    harness `community.values` shape. Returns None if not convertible."""
    if forecast_values is None:
        return None
    if qtype == "binary":
        vals = [float(v) for v in forecast_values]
        return [vals[1]] if len(vals) == 2 else None
    if qtype == "multiple_choice":
        return [float(v) for v in forecast_values]
    if qtype in ("numeric", "date", "discrete"):
        return cdf_to_percentiles([float(v) for v in forecast_values],
                                  [float(b) for b in buckets])
    return None


def cdf_to_percentiles(cdf_values, edges):
    """Invert a CDF given at bucket edges into the 6 harness percentiles.

    cdf_values[i] is the cumulative mass at edges[i]. For target quantile
    q, find the first edge where CDF >= q and linearly interpolate.
    Returns {10:.., 20:.., 40:.., 60:.., 80:.., 90:..} or None.
    """
    if len(cdf_values) != len(edges) or len(edges) < 2:
        return None
    out = {}
    for p in (10, 20, 40, 60, 80, 90):
        target = p / 100.0
        hit = None
        for i, c in enumerate(cdf_values):
            if c >= target:
                hit = i
                break
        if hit is None:
            out[p] = edges[-1]
            continue
        if hit == 0:
            out[p] = edges[0]
            continue
        c0, c1 = cdf_values[hit - 1], cdf_values[hit]
        e0, e1 = edges[hit - 1], edges[hit]
        f = 0.0 if c1 == c0 else (target - c0) / (c1 - c0)
        out[p] = e0 + f * (e1 - e0)
    return out


def cp_at_time(aggregations: dict, forecast_ts: float):
    """Pick the CP history entry whose [start_time, end_time) contains
    forecast_ts. Returns (entry, source) or (None, reason)."""
    if not aggregations:
        return None, "no_aggregations"
    for method in ("recency_weighted", "unweighted", "metaculus_prediction"):
        agg = aggregations.get(method)
        if not agg:
            continue
        history = agg.get("history")
        if history:
            for entry in history:
                start = entry.get("start_time")
                end = entry.get("end_time")
                if start is None:
                    continue
                if start <= forecast_ts and (end is None or forecast_ts < end):
                    return entry, f"history:{method}"
            return None, "history_present_but_no_interval_contains_forecast"
        latest = agg.get("latest")
        if latest:
            return None, "history_unavailable_only_latest_present"
    return None, "history_unavailable"


def question_records(post: dict):
    """Yield (question-dict, post_id) for a post (single or group)."""
    pid = post.get("id")
    if post.get("question"):
        yield post["question"], pid
    group = post.get("group_of_questions") or {}
    for q in group.get("questions") or []:
        yield q, pid
    cond = post.get("conditional") or {}
    for q in (cond.get("question_yes"), cond.get("question_no")):
        if q:
            yield q, pid


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def fetch_peer_snapshots(client: Client,
                         budget_s: float = FEED_WALLCLOCK_S) -> dict:
    """Returns {snapshots: [...], report: {...}}.

    budget_s caps the whole run (feed scan + detail fetches). The feed
    scan additionally stops after MAX_FEED_PAGES pages: the public API
    ignores the project filter, so an uncapped scan walks the entire
    global feed (run #1: 30+ min, zero output, job cancelled).
    """
    deadline = time.monotonic() + budget_s
    report: dict = {"bulk_questions": 0, "resolved_predicted": 0,
                    "with_cp_snapshot": 0, "without_cp_snapshot": 0,
                    "detail_fetches": 0, "notes": []}
    bulk = client.get("/questions/bulk-forecast-read/",
                      {"project": PROJECT_SLUG})
    my = extract_my_forecasts(bulk)
    report["bulk_questions"] = len(my)
    if not my:
        report["notes"].append(
            "bulk-forecast-read returned no parseable forecasts; "
            "falling back to my_forecasts from the posts feed only")
    # Feed with CP, paginated -- HARD CAPPED (see MAX_FEED_PAGES).
    posts: list[dict] = []
    url_params = {"project": PROJECT_ID, "with_cp": "true", "limit": 100}
    pages_fetched = 0
    try:
        page = client.get("/posts/", url_params)
    except PeerFetchError as exc:
        report["notes"].append(f"project-filtered feed failed ({exc}); "
                               "retrying unfiltered with local filtering")
        page = client.get("/posts/", {"with_cp": "true", "limit": 100})
    while True:
        pages_fetched += 1
        results = page.get("results") or []
        for p in results:
            if p.get("default_project", {}).get("id") == PROJECT_ID or \
                    any(s.get("id") == PROJECT_ID
                        for s in (p.get("projects") or {}).get(
                            "question_series") or []):
                posts.append(p)
        print(f"peer feed: page {pages_fetched}: {len(results)} results, "
              f"{len(posts)} matching so far", flush=True)
        next_url = page.get("next")
        if not next_url or len(posts) > 500:
            break
        if pages_fetched >= MAX_FEED_PAGES:
            report["notes"].append(
                f"feed scan stopped after {MAX_FEED_PAGES} pages "
                f"({len(posts)} matching posts found); remaining pages "
                "not scanned -- snapshots limited to scanned posts")
            break
        if time.monotonic() > deadline:
            report["notes"].append(
                f"feed scan stopped: wall-clock budget ({budget_s:.0f}s) "
                f"reached after {pages_fetched} pages")
            break
        page = client.get(next_url.replace(API_BASE, ""))
    by_qid: dict[int, tuple[dict, int]] = {}
    for post in posts:
        for q, pid in question_records(post):
            by_qid.setdefault(int(q["id"]), (q, pid))
    snapshots = []
    for qid in sorted(my):
        q, pid = by_qid.get(qid, (None, None))
        if q is None:
            report["notes"].append(
                f"question {qid} in bulk read but not in the posts feed; "
                "skipped (cannot confirm status)")
            continue
        if q.get("status") != "resolved":
            continue
        report["resolved_predicted"] += 1
        if report["detail_fetches"] >= MAX_DETAIL_FETCHES:
            report["notes"].append(
                "detail-fetch budget (12) reached; remaining resolved "
                "questions deferred to the next run")
            break
        if time.monotonic() > deadline:
            report["notes"].append(
                f"detail fetches stopped: wall-clock budget "
                f"({budget_s:.0f}s) reached after "
                f"{report['detail_fetches']} fetches")
            break
        detail = client.get(f"/posts/{pid}/", {"with_cp": "true"})
        report["detail_fetches"] += 1
        dq = None
        for cand, _ in question_records(detail):
            if int(cand["id"]) == qid:
                dq = cand
                break
        if dq is None:
            report["notes"].append(f"question {qid}: not in detail fetch; skipped")
            continue
        forecasts = my[qid]
        latest_fc = max(forecasts,
                        key=lambda r: r.get("start_time") or r.get("created_at") or "")
        fc_ts = None
        for key in ("start_time", "created_at"):
            raw = latest_fc.get(key)
            if raw is not None:
                fc_ts = float(raw) if isinstance(raw, (int, float)) else None
                break
        entry, source = (None, "no_forecast_timestamp")
        if fc_ts is not None:
            entry, source = cp_at_time(dq.get("aggregations") or {}, fc_ts)
        values = None
        if entry is not None:
            buckets = (dq.get("scaling") or {}).get("continuous_range")
            values = cp_values_for_type(
                dq.get("type"), entry.get("forecast_values"), buckets)
        snap = {
            "question_id": qid,
            "post_id": pid,
            "type": dq.get("type"),
            "title": dq.get("title"),
            "status": "resolved",
            "resolution": dq.get("resolution"),
            "resolution_set_time": dq.get("resolution_set_time"),
            "open_time": dq.get("open_time"),
            "my_forecast": latest_fc,
            "my_forecast_time": fc_ts,
            "community": ({"as_of": fc_ts, "values": values}
                          if values is not None else None),
            "community_source": source,
            "platform_score_data": (
                dq.get("aggregations") or {}).get("recency_weighted", {}).get(
                    "score_data"),
        }
        snapshots.append(snap)
        if values is not None:
            report["with_cp_snapshot"] += 1
        else:
            report["without_cp_snapshot"] += 1
            report["notes"].append(
                f"question {qid}: resolved + predicted, but no "
                f"forecast-time CP ({source}); peer stays n/a")
    return {"snapshots": snapshots, "report": report}


def render_report(result: dict) -> str:
    r = result["report"]
    lines = ["# Peer snapshot fetch",
             "",
             f"- bulk-forecast-read questions: {r['bulk_questions']}",
             f"- resolved AND predicted by the bot: {r['resolved_predicted']}",
             f"- with forecast-time CP snapshot: {r['with_cp_snapshot']}",
             f"- resolved but CP unavailable (peer stays n/a): "
             f"{r['without_cp_snapshot']}",
             f"- detail fetches used: {r['detail_fetches']} "
             f"(budget {MAX_DETAIL_FETCHES})",
             ""]
    for s in result["snapshots"]:
        cp = "CP@" + str(s["my_forecast_time"]) if s["community"] else "CP n/a"
        lines.append(f"- Q{s['question_id']} ({s['type']}): "
                     f"resolution={s['resolution']!r}, {cp}, "
                     f"source={s['community_source']}")
    if r["notes"]:
        lines += ["", "## Notes"]
        lines += [f"- {n}" for n in r["notes"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Pull the bot's own forecasts + CP snapshots (read-only)")
    ap.add_argument("--out", default="peer_out")
    args = ap.parse_args(argv)
    token = os.environ.get("METACULUS_TOKEN")
    if not token:
        print("METACULUS_TOKEN is not set (read from the environment only; "
              "the script never prompts for a token)", file=sys.stderr)
        return 2
    try:
        result = fetch_peer_snapshots(Client(token))
    except PeerFetchError as exc:
        print(f"peer fetch failed: {exc}", file=sys.stderr)
        return 2
    outdir = os.path.join(os.getcwd(), args.out)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "peer_snapshots.json"), "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(outdir, "peer_report.md"), "w") as fh:
        fh.write(render_report(result))
    print(render_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
