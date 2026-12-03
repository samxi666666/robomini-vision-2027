"""Cross-check complete referee rounds without combining separate attempts.

This auxiliary check cannot authenticate a log or certify organizer approval.
Retain the original events file and its matching video/bag and simulator version.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

MODES = ("fixed", "random_fixed", "small", "big")


def _time(row):
    value = float(row["sim_time_s"])
    if not math.isfinite(value):
        raise ValueError("non-finite sim_time_s")
    return value


def _integers(values, length, maximum=None):
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError("wrong vector length")
    if any(type(v) is not int or v < 0 or (maximum is not None and v > maximum)
           for v in values):
        raise ValueError("invalid integer vector")
    return tuple(values)


@dataclass
class _Segment:
    key: tuple
    started: float
    states: tuple
    clean_start: bool
    active: set
    baseline: tuple = None
    baseline_time: float = None
    hits: list = field(default_factory=list)
    complete_at: float = None
    completion_score: tuple = None
    completion_score_time: float = None
    last_state_time: float = None
    errors: list = field(default_factory=list)

    def score(self, stamp, counts, window):
        # A round may wait arbitrarily long before its first shot. A score
        # explicitly received INSIDE this clean segment, before any observed
        # hit or activation, is still a valid baseline. Do not reuse a previous
        # segment's cached score; the short window applies only to completion.
        if (self.baseline is None and self.clean_start and not self.hits
                and not self.active and stamp >= self.started):
            self.baseline = counts
            self.baseline_time = stamp
        if self.complete_at is not None and abs(stamp - self.complete_at) <= window:
            self.completion_score = counts
            self.completion_score_time = stamp

    def result(self, index, session_id, window):
        reasons = list(self.errors)
        targets = [target for _, target in self.hits]
        if not self.clean_start:
            reasons.append("No clean start with zero active and one pending target was observed.")
        if len(targets) != 5 or set(targets) != set(range(5)):
            reasons.append("This segment does not contain exactly five distinct valid target hits.")
        if self.complete_at is None:
            reasons.append("No final referee state with all five targets active was observed.")
        elif not self.hits or abs(max(t for t, _ in self.hits) - self.complete_at) > window:
            reasons.append("The final hit and all-active state are outside the confirmation window.")
        delta = None
        if self.baseline is None or self.completion_score is None:
            reasons.append("A score baseline and completion score in this round are both required.")
        else:
            deltas = [b - a for a, b in zip(self.baseline, self.completion_score)]
            mode_index = MODES.index(self.key[0])
            delta = deltas[mode_index]
            if delta < 5:
                reasons.append("The corresponding mode_hits increment is below five.")
            if any(d < 0 for d in deltas):
                reasons.append("Score counters regressed within the segment.")
            if any(d for i, d in enumerate(deltas) if i != mode_index):
                reasons.append("Other modes gained hits inside this round's score interval.")
        return dict(session_id=session_id, segment_index=index, mode=self.key[0],
                    round=self.key[1], started_s=self.started,
                    clean_start=self.clean_start, final_all_active=self.complete_at is not None,
                    valid_hits=len(targets), distinct_targets=len(set(targets)),
                    baseline_time_s=self.baseline_time,
                    baseline_mode_hits=None if self.baseline is None else list(self.baseline),
                    completion_score_time_s=self.completion_score_time,
                    mode_hits_increment=delta, evidence_supported=not reasons,
                    reasons=reasons)


def assess_events(rows, confirmation_window_s=0.5):
    """Return JSON-compatible session/round evidence from original receive order.

    Required records: start(session_id), referee_state(mode, round, target_states),
    referee_hit(valid, target), score(mode_hits), each with sim_time_s. The control
    'mode' event is ignored; referee snapshots establish the round being checked.
    Tail hit/state/score callbacks may arrive in either order within the window
    INSIDE one round. Ambiguous records crossing a reset/new round are rejected.
    The baseline must be an explicit score event inside a clean segment, before
    its first valid hit or active state; there is no startup timing deadline.
    """
    window = float(confirmation_window_s)
    if not math.isfinite(window) or window <= 0:
        raise ValueError("confirmation_window_s must be positive and finite")
    sessions = []
    session = segment = previous_time = latest_score = None

    def finish_segment():
        nonlocal segment
        if segment is not None:
            session["segments"].append(segment.result(
                len(session["segments"]) + 1, session["session_id"], window))
            segment = None

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every log row must be a JSON object")
        event = row.get("event")
        if event == "start":
            if session is not None:
                finish_segment()
            session_id = row.get("session_id")
            valid_id = isinstance(session_id, str) and bool(session_id)
            session = dict(session_id=session_id if valid_id else f"missing-id-{len(sessions)+1}",
                           segments=[], errors=[])
            if not valid_id:
                session["errors"].append("Start record has no session_id.")
            sessions.append(session)
            segment = previous_time = latest_score = None
        if session is None:
            session = dict(session_id="missing-start", segments=[],
                           errors=["No start record was observed."])
            sessions.append(session)
        try:
            stamp = _time(row)
        except (KeyError, TypeError, ValueError):
            session["errors"].append("An event has an invalid sim_time_s.")
            continue
        if previous_time is not None and stamp < previous_time - 1e-6:
            finish_segment()
            latest_score = None
        previous_time = stamp

        if event == "referee_state":
            try:
                mode, round_number = row["mode"], row["round"]
                states = _integers(row["target_states"], 5, 2)
                if mode not in MODES or type(round_number) is not int or round_number < 0:
                    raise ValueError("invalid mode or round")
            except (KeyError, TypeError, ValueError):
                if segment is not None:
                    segment.errors.append("Malformed referee state.")
                else:
                    session["errors"].append("Malformed referee state.")
                continue
            key = (mode, round_number)
            active = {i for i, state in enumerate(states) if state == 2}
            if segment is not None and (segment.key != key or not segment.active.issubset(active)):
                finish_segment()
            if segment is None:
                segment = _Segment(key, stamp, states,
                                   not active and states.count(1) == 1, active,
                                   last_state_time=stamp)
            else:
                segment.states, segment.active = states, active
                segment.last_state_time = stamp
            if states.count(1) > 1:
                segment.errors.append("Referee state has more than one pending target.")
            if len(active) == 5 and segment.complete_at is None:
                segment.complete_at = stamp
                if latest_score is not None:
                    segment.score(*latest_score, window)

        elif event == "referee_hit" and row.get("valid") is True:
            target = row.get("target")
            if segment is not None:
                if type(target) is int and 0 <= target < 5:
                    segment.hits.append((stamp, target))
                else:
                    segment.errors.append("Valid-hit record has an invalid target index.")

        elif event == "score":
            try:
                counts = _integers(row["mode_hits"], 4)
            except (KeyError, TypeError, ValueError):
                if segment is not None:
                    segment.errors.append("Malformed score counters.")
                continue
            regressed = latest_score is not None and any(
                new < old for old, new in zip(latest_score[1], counts))
            if regressed:
                # Reset is a boundary even without a changed state. Only reuse
                # a just-observed clean state before any progress.
                clean = (segment is not None and segment.clean_start
                         and not segment.active and not segment.hits
                         and stamp - segment.last_state_time <= window)
                key = segment.key if clean else None
                states = segment.states if clean else None
                finish_segment()
                if clean:
                    segment = _Segment(key, stamp, states, True, set(), last_state_time=stamp)
            latest_score = (stamp, counts)
            if segment is not None:
                segment.score(stamp, counts, window)
    if session is not None:
        finish_segment()

    by_mode = {mode: {"supported_segments": []} for mode in MODES}
    ids = Counter(s["session_id"] for s in sessions)
    for session in sessions:
        if ids[session["session_id"]] > 1:
            session["errors"].append("Duplicate session_id: independently identify the runs.")
        for item in session["segments"]:
            if session["errors"]:
                item["evidence_supported"] = False
                item["reasons"].extend(session["errors"])
            if item["evidence_supported"]:
                by_mode[item["mode"]]["supported_segments"].append(dict(
                    session_id=item["session_id"], segment_index=item["segment_index"]))
    return dict(sessions=sessions, by_mode=by_mode,
                all_four_modes_supported=all(v["supported_segments"] for v in by_mode.values()),
                official_certification=False, confirmation_window_s=window,
                note="Auxiliary log cross-check only. Match points are not midterm marks. "
                     "Retain the unedited log, matching video/bag, simulator version and organizer review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", help="Original ROS node events.jsonl")
    parser.add_argument("--confirmation-window-s", type=float, default=0.5)
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in Path(args.events).read_text().splitlines() if line.strip()]
        report = assess_events(rows, args.confirmation_window_s)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Cannot check evidence: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
