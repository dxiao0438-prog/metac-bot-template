#!/usr/bin/env python3
"""Unit tests for the P7 multiple-choice parse ladder (2026-12-07).

Stdlib only. No network, no LLM, no Metaculus login.
Covers: L1 primary parse (decimals / bare numbers / sum rule), L2 regex
fallback (letter/name variant families), L3 re-ask with error feedback,
L4 uniform fallback + evidence exclusion, and post 46770 end-to-end
(mock unchanged vs the 215212Z baseline; run-#2-shaped letter output
rescued at L2).

Run: python3 -m unittest discover -s tests -v
"""

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backtest as bt
from backtest import (Config, ParseError, Question,
                      build_ranking, extract_option_list_with_percentage_afterwards,
                      paired_bootstrap, parse_forecast, run_backtest,
                      run_question)

FIXTURES = Path(__file__).resolve().parent.parent / "questions"
CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def load_fixture(name):
    return Question.from_fixture(json.loads((FIXTURES / name).read_text()))


def make_mc_q(**over):
    d = {
        "post_id": 46770, "question_id": 47027, "type": "multiple_choice",
        "title": "Who will be elected leader of the Senate Democratic "
                 "Caucus in the 120th Congress?",
        "options": ["Chuck Schumer", "Chris Van Hollen", "Other"],
        "scaling": {}, "open_time": "2026-11-28T15:00:00Z",
        "resolution_set_time": "2026-12-01T16:29:38Z",
        "resolution": "Chuck Schumer", "community": None,
        "evidence": [], "mock_anchor": {"probs": [0.7, 0.2, 0.1]},
        "synthetic": True,
    }
    d.update(over)
    return Question.from_fixture(d)


BASE_CONFIG = Config(name="test")

# The exact shape that killed run #2 (post 46770, 6/6 fallback): letter
# labels with bare numbers, which the primary parser cannot map.
RUN2_SHAPE = (
    "Reasoning: the incumbent is the status quo; challengers rarely win.\n"
    "Option_A: 45\n"
    "Option_B: 40\n"
    "Option_C: 15\n"
)


class TestP7Level1(unittest.TestCase):
    def test_decimals_accepted(self):
        q = make_mc_q()
        self.assertEqual(
            parse_forecast("Chuck Schumer: 0.45\nChris Van Hollen: 0.40\n"
                           "Other: 0.15\n", q),
            [0.45, 0.40, 0.15])

    def test_bare_numbers_read_as_percentages(self):
        q = make_mc_q()
        self.assertEqual(
            parse_forecast("Chuck Schumer: 45\nChris Van Hollen: 40\n"
                           "Other: 15\n", q),
            [0.45, 0.40, 0.15])

    def test_percentages_still_accepted(self):
        q = make_mc_q()
        self.assertEqual(
            parse_forecast("Chuck Schumer: 45%\nChris Van Hollen: 40%\n"
                           "Other: 15%\n", q),
            [0.45, 0.40, 0.15])

    def test_sum_outside_band_rejected(self):
        q = make_mc_q()
        with self.assertRaises(ParseError) as ctx:
            parse_forecast("Chuck Schumer: 0.50\nChris Van Hollen: 0.50\n"
                           "Other: 0.50\n", q)
        self.assertIn("sum to 1.500", str(ctx.exception))

    def test_value_over_one_rejected(self):
        q = make_mc_q()
        with self.assertRaises(ParseError):
            parse_forecast("Chuck Schumer: 150%\nChris Van Hollen: 0%\n"
                           "Other: 0%\n", q)

    def test_letter_lines_rejected_by_primary(self):
        # This is the run #2 failure shape: primary parse must fail here
        # (letters are L2's job, not L1's).
        q = make_mc_q()
        with self.assertRaises(ParseError) as ctx:
            parse_forecast(RUN2_SHAPE, q)
        self.assertIn("options parsed []", str(ctx.exception))


class TestP7Level2(unittest.TestCase):
    def test_option_underscore_percent(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "Option_A: 45%\nOption_B: 40%\nOption_C: 15%\n", q.options),
            [0.45, 0.40, 0.15])

    def test_option_space_and_bare_numbers(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "Option A: 45\nOption B: 40\nOption C: 15\n", q.options),
            [0.45, 0.40, 0.15])

    def test_bare_letters(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "A: 45%\nB: 40%\nC: 15%\n", q.options),
            [0.45, 0.40, 0.15])

    def test_parenthesised_letters(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "(A) 45%\n(B) 40%\n(C) 15%\n", q.options),
            [0.45, 0.40, 0.15])

    def test_dash_separator(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "Option_A - 45%\nOption_B - 40%\nOption_C - 15%\n", q.options),
            [0.45, 0.40, 0.15])

    def test_quoted_names(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                'Option "Chuck Schumer": 45%\n'
                'Option "Chris Van Hollen": 40%\n'
                'Option "Other": 15%\n', q.options),
            [0.45, 0.40, 0.15])

    def test_name_parenthesised_value(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "Chuck Schumer (45%)\nChris Van Hollen (40%)\nOther (15%)\n",
                q.options),
            [0.45, 0.40, 0.15])

    def test_decimals_via_letters(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                "Option_A: 0.45\nOption_B: 0.40\nOption_C: 0.15\n", q.options),
            [0.45, 0.40, 0.15])

    def test_run2_shape_rescued(self):
        q = make_mc_q()
        self.assertEqual(
            extract_option_list_with_percentage_afterwards(
                RUN2_SHAPE, q.options),
            [0.45, 0.40, 0.15])

    def test_sum_outside_band_rejected(self):
        q = make_mc_q()
        with self.assertRaises(ParseError) as ctx:
            extract_option_list_with_percentage_afterwards(
                "Option_A: 50\nOption_B: 50\nOption_C: 50\n", q.options)
        self.assertIn("sum to 1.500", str(ctx.exception))

    def test_incomplete_set_rejected(self):
        q = make_mc_q()
        with self.assertRaises(ParseError) as ctx:
            extract_option_list_with_percentage_afterwards(
                "Option_A: 60%\nOption_B: 40%\n", q.options)
        self.assertIn("2/3 options", str(ctx.exception))

    def test_conflicting_values_rejected(self):
        q = make_mc_q()
        with self.assertRaises(ParseError) as ctx:
            extract_option_list_with_percentage_afterwards(
                "Option_A: 45%\nOption_A: 50%\nOption_B: 40%\n"
                "Option_C: 15%\n", q.options)
        self.assertIn("conflicting", str(ctx.exception))

    def test_reasoning_prose_without_numbers_does_not_match(self):
        q = make_mc_q()
        with self.assertRaises(ParseError):
            extract_option_list_with_percentage_afterwards(
                "Reasoning: A: the status quo holds. B: an upset is "
                "possible. C: something else entirely.\n", q.options)


class TestP7Level3(unittest.TestCase):
    def test_reask_rescues_after_garbage_first_answer(self):
        q = make_mc_q()

        class ReaskMock(bt.LlmBackend):
            def __init__(self):
                self.prompts = []

            def invoke(self, prompt, attempt=0, raw=False):
                self.prompts.append((attempt, prompt))
                if attempt == 0:
                    return ("I think Schumer wins. No numbers here, "
                            "just vibes.")
                return ("Chuck Schumer: 70%\nChris Van Hollen: 20%\n"
                        "Other: 10%\n")

        backend = ReaskMock()
        r = run_question(q, BASE_CONFIG, backend)
        self.assertEqual(r["status"], "scored")
        self.assertFalse(r["fallback"])
        self.assertEqual(r["p7_level"], 3)
        self.assertEqual(r["parse_levels"], [3])
        self.assertAlmostEqual(r["forecast"][0], 0.7)
        # The re-ask prompt is format-only and carries the error feedback.
        reask_attempt, reask_prompt = backend.prompts[1]
        self.assertEqual(reask_attempt, 0 + bt.P7_REASK_ATTEMPT_OFFSET)
        self.assertIn("could not be parsed", reask_prompt)
        self.assertIn("Chuck Schumer", reask_prompt)
        self.assertNotIn("Reasoning", reask_prompt)


class TestP7Level4(unittest.TestCase):
    def test_always_garbage_becomes_uniform_scored_fallback(self):
        q = make_mc_q()

        class GarbageMock(bt.LlmBackend):
            def invoke(self, prompt, attempt=0, raw=False):
                return "no numbers anywhere in this text at all"

        r = run_question(q, BASE_CONFIG, GarbageMock())
        self.assertEqual(r["status"], "scored")
        self.assertTrue(r["fallback"])
        self.assertEqual(r["p7_level"], 4)
        self.assertEqual(r["parse_levels"], [4])
        self.assertEqual(r["forecast"], [1 / 3, 1 / 3, 1 / 3])
        self.assertAlmostEqual(r["score"]["log_score"], math.log(1 / 3),
                               places=9)

    def test_uniform_fallback_excluded_from_ranking_evidence(self):
        clean = {"post_id": 1, "question_id": 1, "type": "binary",
                 "title": "B", "options": None, "scaling": {},
                 "open_time": "2026-11-01T00:00:00Z",
                 "resolution_set_time": "2026-11-20T00:00:00Z",
                 "resolution": "yes", "community": None, "evidence": [],
                 "mock_anchor": {"p_yes": 0.7}, "synthetic": True}
        fb = {"post_id": 46770, "question_id": 47027,
              "type": "multiple_choice", "title": "MC",
              "options": ["Chuck Schumer", "Chris Van Hollen", "Other"],
              "scaling": {}, "open_time": "2026-11-28T15:00:00Z",
              "resolution_set_time": "2026-12-01T16:29:38Z",
              "resolution": "Chuck Schumer", "community": None,
              "evidence": [], "mock_anchor": {"probs": [0.7, 0.2, 0.1]},
              "synthetic": True}
        qs = [Question.from_fixture(clean), Question.from_fixture(fb)]

        class GarbageMC(bt.LlmBackend):
            def invoke(self, prompt, attempt=0, raw=False):
                if "multiple" in prompt or "Schumer" in prompt:
                    return "no numbers anywhere"
                return "Probability: 70%"

        # Build results by hand through run_question (mock for binary is
        # bypassed here: GarbageMC answers the binary cleanly).
        cfg = Config(name="t")
        results = [run_question(q, cfg, GarbageMC()) for q in qs]
        self.assertEqual(results[0]["status"], "scored")
        self.assertFalse(results[0]["fallback"])
        self.assertEqual(results[1]["status"], "scored")
        self.assertTrue(results[1]["fallback"])
        ranking = build_ranking({"t": results}, [cfg])
        row = ranking[0]
        self.assertEqual(row["n_scored"], 2)
        self.assertEqual(row["n_evidence"], 1)
        self.assertEqual(row["n_fallback"], 1)
        # Mean over evidence only: the binary log score alone.
        self.assertAlmostEqual(row["mean_log_score"], math.log(0.7),
                               places=9)

    def test_bootstrap_excludes_fallback_questions(self):
        results = {
            "a": [{"post_id": 1, "status": "scored", "fallback": False,
                   "score": {"log_score": -0.1}},
                  {"post_id": 2, "status": "scored", "fallback": True,
                   "score": {"log_score": -1.1}}],
            "b": [{"post_id": 1, "status": "scored", "fallback": False,
                   "score": {"log_score": -0.2}},
                  {"post_id": 2, "status": "scored", "fallback": True,
                   "score": {"log_score": -1.2}}],
        }
        boot = paired_bootstrap(results, "a", n_boot=50)
        self.assertEqual(boot["b"]["n_shared"], 1)
        self.assertAlmostEqual(boot["b"]["mean_diff_vs_leader"], -0.1,
                               places=9)


class TestP7Post46770(unittest.TestCase):
    # Baseline: runs/summary_20261206T215212Z.md (mock, pre-P7).
    BASELINE_46770 = {
        "A 1x1 mean clip01": -0.2797,
        "B 1x3 mean clip01": -0.3565,
        "C 1x3 median clip01": -0.3852,
        "D 1x3 mean noclip": -0.4071,
        "E 1x3 mean clip03": -0.3725,
        "F 1x3 mean clip01 P1b": -0.3193,
    }

    def test_mock_46770_scores_unchanged(self):
        q = load_fixture("post_46770.json")
        configs = [Config.from_file(p) for p in sorted(CONFIGS.glob("*.json"))]
        record, results = run_backtest([q], configs, Path("/tmp"),
                                       dry_run=True, backend_name="mock")
        for cfg in configs:
            r = results[cfg.name][0]
            self.assertEqual(r["status"], "scored", cfg.name)
            self.assertFalse(r["fallback"], cfg.name)
            self.assertEqual(r["p7_level"], 1, cfg.name)
            self.assertAlmostEqual(
                r["score"]["log_score"],
                self.BASELINE_46770[cfg.name], places=4, msg=cfg.name)

    def test_mock_full_run_matches_baseline(self):
        questions = [load_fixture(n) for n in
                     ("post_46429.json", "post_46770.json", "post_46466.json")]
        configs = [Config.from_file(p) for p in sorted(CONFIGS.glob("*.json"))]
        record, results = run_backtest(questions, configs, Path("/tmp"),
                                       dry_run=True, backend_name="mock")
        for row in record["ranking"]:
            self.assertEqual(row["n_scored"], 3, row["config"])
            self.assertEqual(row["n_evidence"], 3, row["config"])
            self.assertEqual(row["n_fallback"], 0, row["config"])
            self.assertEqual(row["n_p7_rescued"], 0, row["config"])
        means = {r["config"]: r["mean_log_score"] for r in record["ranking"]}
        self.assertAlmostEqual(means["A 1x1 mean clip01"], -2.9591, places=4)
        self.assertAlmostEqual(means["B 1x3 mean clip01"], -2.9126, places=4)
        self.assertAlmostEqual(means["C 1x3 median clip01"], -3.0239, places=4)
        self.assertAlmostEqual(means["D 1x3 mean noclip"], -3.0153, places=4)
        self.assertAlmostEqual(means["E 1x3 mean clip03"], -3.0334, places=4)
        self.assertAlmostEqual(means["F 1x3 mean clip01 P1b"], -3.0064, places=4)

    def test_run2_shaped_output_rescued_at_level2(self):
        q = make_mc_q()

        class LetterMock(bt.LlmBackend):
            def invoke(self, prompt, attempt=0, raw=False):
                return RUN2_SHAPE

        cfg = Config.from_file(CONFIGS / "b_1x3_mean_clip01.json")
        r = run_question(q, cfg, LetterMock())
        self.assertEqual(r["status"], "scored")
        self.assertFalse(r["fallback"])
        self.assertEqual(r["p7_level"], 2)
        self.assertEqual(r["parse_levels"], [2, 2, 2])
        self.assertAlmostEqual(r["forecast"][0], 0.45, places=9)
        self.assertAlmostEqual(r["score"]["log_score"], math.log(0.45),
                               places=9)

    def test_mock_determinism_across_two_runs(self):
        questions = [load_fixture(n) for n in
                     ("post_46429.json", "post_46770.json", "post_46466.json")]
        configs = [Config.from_file(p) for p in sorted(CONFIGS.glob("*.json"))]
        _, res1 = run_backtest(questions, configs, Path("/tmp"),
                               dry_run=True, backend_name="mock")
        _, res2 = run_backtest(questions, configs, Path("/tmp"),
                               dry_run=True, backend_name="mock")
        for cfg in configs:
            for a, b in zip(res1[cfg.name], res2[cfg.name]):
                self.assertEqual(a["score"], b["score"], cfg.name)
                self.assertEqual(a["forecast"], b["forecast"], cfg.name)
                self.assertEqual(a["p7_level"], b["p7_level"], cfg.name)


if __name__ == "__main__":
    unittest.main()
