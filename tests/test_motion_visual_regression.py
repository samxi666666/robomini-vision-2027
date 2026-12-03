"""Regression for visual-angle noise and real big-mode target-switch losses.

Recorded coordinates are detector/camera reconstructions, not rune-state truth.
Future recorded frames are used only as held-out evaluation observations.
"""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from energy_aim.motion import PhaseTracker


def wrapped_five_error(a, b):
    return abs(math.atan2(math.sin(5*(a-b)), math.cos(5*(a-b)))/5)


class VisualMotionRegressionTests(unittest.TestCase):
    def test_recorded_big_visual_trajectory_becomes_ready_before_first_switch(self):
        raw = json.loads((Path(__file__).parent/'data'/'native_big_visual.json').read_text())
        samples = raw['samples']
        tracker = PhaseTracker()
        ready, errors = [], []
        times = np.array([p[0] for p in samples])
        for i, (t, x, _, z) in enumerate(samples):
            tracker.update(t, math.atan2(z-.928, x))
            # Evaluate regularly without pretending to recreate detector frames.
            if i % 10:
                continue
            model = tracker.predict(.2, 'big')
            if model is None:
                continue
            ready.append(t)
            j = int(np.searchsorted(times, t+.2))
            if j < len(samples) and times[j]-t <= .23:
                horizon = times[j]-t
                prediction = tracker.predict(horizon, 'big')
                future = math.atan2(samples[j][3]-.928, samples[j][1])
                errors.append(wrapped_five_error(prediction['angle_rad'], future))
        self.assertGreater(len(ready), 20)
        self.assertLess(ready[0]-times[0], 3.)
        # Includes independent visual centroid/feedback noise in evaluation too.
        self.assertLess(float(np.median(errors)), .025)
        self.assertLess(float(np.percentile(errors, 95)), .065)

    def test_independent_noisy_rule_sequences_and_short_horizon_accuracy(self):
        for seed, a, w, phi, direction in [(319, .79, 1.889, 2.4, 1),
                                            (721, 1.04, 1.997, -.6, -1),
                                            (145, .92, 1.942, -.1, 1)]:
            rng = np.random.default_rng(seed)
            tracker = PhaseTracker()
            times = np.cumsum(rng.uniform(.016, .045, 140))
            times = times[times < 3.]
            def truth(t):
                return direction*((2.090-a)*t+a/w*(math.cos(phi)-math.cos(w*t+phi)))
            for i, t in enumerate(times):
                angle = truth(t)+(i//21)*2*math.pi/5+rng.normal(0, .004)
                tracker.update(t, math.atan2(math.sin(angle), math.cos(angle)))
            prediction = tracker.predict(.25, 'big')
            self.assertIsNotNone(prediction)
            self.assertLess(abs(prediction['delta_rad']-(truth(times[-1]+.25)-truth(times[-1]))), .025)
            self.assertLessEqual(prediction['residual_rad'], .04)
            self.assertLessEqual(prediction['validation_holdout_rad'], .04)
            self.assertLessEqual(prediction['prediction_stability_rad'], .03)
            self.assertIsNone(tracker.predict(.5, 'big'))

    def test_noise_allowance_does_not_bridge_ambiguous_gaps_or_big_jumps(self):
        tracker = PhaseTracker()
        for t in np.arange(0, 2.8, .02):
            tracker.update(t, -1.2*t+.004*math.sin(217*t))
        self.assertGreater(len(tracker.samples), 100)
        tracker.update(3.3, -3.96)  # .52-second loss must never be modulo-unwrapped
        self.assertEqual(len(tracker.samples), 1)
        self.assertIsNone(tracker.predict(.2, 'big'))
        tracker.update(3.31, -3.66)  # .30-rad jump in .01s exceeds noise allowance
        self.assertEqual(len(tracker.samples), 1)
        self.assertIsNone(tracker.predict(.2, 'big'))


if __name__ == '__main__':
    unittest.main()
