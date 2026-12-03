"""Evidence must establish a whole round, not combine failed attempts."""
import importlib.util
from pathlib import Path
import sys
import unittest

SPEC = importlib.util.spec_from_file_location(
    "robomini_evidence_check", Path(__file__).parents[1] / "tools/check_evidence.py")
CHECKER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CHECKER
SPEC.loader.exec_module(CHECKER)
assess_events = CHECKER.assess_events


def row(event, stamp, **fields):
    return dict(event=event, sim_time_s=stamp, **fields)


def state(stamp, active=(), mode="fixed", round_number=0):
    values = [2 if i in active else 0 for i in range(5)]
    remaining = [i for i in range(5) if i not in active]
    if remaining:
        values[remaining[0]] = 1
    return row("referee_state", stamp, mode=mode, round=round_number, target_states=values)


def score(stamp, count, mode="fixed"):
    counts = [0] * 4
    counts[CHECKER.MODES.index(mode)] = count
    return row("score", stamp, mode_hits=counts, total=count * 30, penalty=0, balls_fired=count)


def clean_run(session="a", order="hit-state-score", mode="fixed", round_number=0):
    result = [row("start", 0, session_id=session),
              state(.01, mode=mode, round_number=round_number), score(.02, 0, mode)]
    active = []
    for target in range(5):
        stamp = .2 + target * .3
        active.append(target)
        records = {
            "hit": row("referee_hit", stamp, valid=True, target=target),
            "state": state(stamp, active, mode, round_number),
            "score": score(stamp, target + 1, mode),
        }
        for offset, name in enumerate(order.split("-")):
            record = records[name].copy()
            record["sim_time_s"] += offset * .01
            result.append(record)
    return result


def supported(report):
    return [segment for session in report["sessions"] for segment in session["segments"]
            if segment["evidence_supported"]]


class EvidenceTests(unittest.TestCase):
    def test_complete_round_with_callback_reordering(self):
        for order in ["hit-state-score", "state-score-hit", "score-hit-state"]:
            with self.subTest(order=order):
                report = assess_events(clean_run(order=order))
                self.assertEqual(len(supported(report)), 1)
                self.assertEqual(supported(report)[0]["mode_hits_increment"], 5)
                self.assertFalse(report["official_certification"])
                self.assertFalse(report["all_four_modes_supported"])

    def test_two_starts_cannot_combine_partial_runs(self):
        first = clean_run("a")[:3 + 3 * 3]
        second = clean_run("b")[:3]
        for i, target in enumerate([2, 3, 4]):
            second.append(row("referee_hit", .3 + i * .3, valid=True, target=target))
        report = assess_events(first + second)
        self.assertEqual(len(report["sessions"]), 2)
        self.assertEqual(supported(report), [])

    def test_same_mode_reset_cannot_combine_hits(self):
        rows = clean_run()[:3 + 3 * 3]
        rows += [state(1.2), score(1.21, 0)]
        for i, target in enumerate([2, 3, 4]):
            rows.append(row("referee_hit", 1.4 + i * .2, valid=True, target=target))
        rows += [state(2., range(5)), score(2.01, 5)]
        self.assertEqual(supported(assess_events(rows)), [])

    def test_new_round_number_is_a_boundary(self):
        rows = clean_run(mode="small", round_number=1)[:3 + 3 * 3]
        rows += [state(1.2, mode="small", round_number=2), score(1.21, 3, "small")]
        for i, target in enumerate([2, 3, 4]):
            rows.append(row("referee_hit", 1.4 + i * .2, valid=True, target=target))
        rows += [state(2., range(5), "small", 2), score(2.01, 8, "small")]
        self.assertEqual(supported(assess_events(rows)), [])

    def test_clock_reset_cannot_combine_hits(self):
        rows = clean_run()[:3 + 3 * 3]
        rows += [state(0), score(.01, 0)]
        for i, target in enumerate([2, 3, 4]):
            rows.append(row("referee_hit", .2 + i * .2, valid=True, target=target))
        rows += [state(.8, range(5)), score(.81, 5)]
        self.assertEqual(supported(assess_events(rows)), [])

    def test_missing_start_clean_state_or_score_is_rejected(self):
        rows = clean_run()
        variants = [rows[1:], [r for r in rows if r.get("target_states") != [1, 0, 0, 0, 0]],
                    [r for r in rows if r["event"] != "score"]]
        for candidate in variants:
            self.assertEqual(supported(assess_events(candidate)), [])

    def test_duplicate_target_and_late_confirmation_are_rejected(self):
        rows = clean_run()
        hits = [r for r in rows if r["event"] == "referee_hit"]
        hits[-1]["target"] = 0
        self.assertEqual(supported(assess_events(rows)), [])
        rows = clean_run(order="state-score-hit")
        rows[-1]["sim_time_s"] += 1.
        self.assertEqual(supported(assess_events(rows)), [])

    def test_score_reset_without_state_reset_is_a_boundary(self):
        rows = clean_run()[:3 + 3 * 3]
        rows += [score(1.2, 0)]
        for i, target in enumerate([2, 3, 4]):
            rows.append(row("referee_hit", 1.4 + i * .2, valid=True, target=target))
        rows += [state(2., range(5)), score(2.01, 5)]
        self.assertEqual(supported(assess_events(rows)), [])

    def test_score_increment_and_session_identity_are_required(self):
        rows = clean_run()
        rows[-1]["mode_hits"][0] = 4
        self.assertEqual(supported(assess_events(rows)), [])
        rows = clean_run()
        rows[0]["session_id"] = {"invalid": "not a string"}
        self.assertEqual(supported(assess_events(rows)), [])
        self.assertEqual(supported(assess_events(clean_run() + clean_run())), [])

    def test_a_complete_new_round_after_reset_can_be_supported(self):
        rows = clean_run()[:3 + 3 * 3]
        second = clean_run()[1:]
        for record in second:
            record["sim_time_s"] += 2.
        report = assess_events(rows + second)
        self.assertEqual(len(supported(report)), 1)
        self.assertEqual(supported(report)[0]["valid_hits"], 5)

    def test_native_big_round_score_before_first_hit_is_a_valid_delayed_baseline(self):
        # Reduced from the native Gazebo successful round: clock initialization
        # produced t=0 records, while the new clean round began at t=249.450.
        # Its explicit no-hit score arrived with the first shot at t=251.461,
        # before the first valid hit at t=251.607. It must not expire after .5s.
        def native_score(stamp, count, balls):
            return row("score", stamp, total=600 + 60 * count,
                       mode_hits=[5, 5, 5, count], penalty=0, balls_fired=balls)

        rows = [row("start", 0., session_id="native-big-regression"),
                row("referee_state", 0., mode="big", round=2,
                    target_states=[0, 1, 0, 0, 0]),
                native_score(0., 0, 16),
                row("referee_state", 249.450, mode="big", round=3,
                    target_states=[0, 0, 0, 0, 1]),
                native_score(251.461, 0, 17)]
        observations = [
            (251.607, 4, 251.610, [1, 0, 0, 0, 2], 251.610, 17),
            (252.131, 0, 252.133, [2, 0, 1, 0, 2], 252.133, 18),
            (254.556, 2, 254.558, [2, 0, 2, 1, 2], 254.558, 19),
            (264.243, 1, 264.247, [2, 2, 2, 1, 2], 264.247, 22),
            (264.911, 3, 264.911, [2, 2, 2, 2, 2], 264.914, 23),
        ]
        for count, (hit_time, target, state_time, states, score_time, balls) in enumerate(observations, 1):
            rows += [row("referee_hit", hit_time, valid=True, target=target),
                     row("referee_state", state_time, mode="big", round=3, target_states=states),
                     native_score(score_time, count, balls)]
        report = assess_events(rows)
        self.assertEqual(len(supported(report)), 1)
        complete = supported(report)[0]
        self.assertEqual(complete["segment_index"], 2)
        self.assertEqual(complete["round"], 3)
        self.assertEqual(complete["baseline_time_s"], 251.461)
        self.assertEqual(complete["baseline_mode_hits"], [5, 5, 5, 0])
        self.assertEqual(complete["mode_hits_increment"], 5)
        # The old segment's t=0 score must not fill the new segment's baseline.
        without_in_segment_baseline = [r for r in rows if r["sim_time_s"] != 251.461]
        self.assertEqual(supported(assess_events(without_in_segment_baseline)), [])

    def test_cached_score_before_clean_segment_cannot_be_inherited(self):
        rows = clean_run()
        rows = [rows[0], score(.005, 0), rows[1]] + rows[3:]
        self.assertEqual(supported(assess_events(rows)), [])

    def test_delayed_score_after_first_valid_hit_cannot_be_a_baseline(self):
        rows = clean_run()
        rows = [r for r in rows if r["sim_time_s"] != .02]
        # No pre-hit score remains; later counters cannot establish zero progress.
        self.assertEqual(supported(assess_events(rows)), [])


if __name__ == "__main__":
    unittest.main()
