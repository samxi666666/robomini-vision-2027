"""Five-target phase tracking and bounded rule-model angular prediction.

Inputs must be angles measured in the RECTIFIED physical rotor plane. Raw image
angles under perspective do not satisfy this model. A common direction and
center must be maintained. This module does not obtain them from ground truth.
"""
from collections import deque
import math

import numpy as np


class PhaseTracker:
    """Remove target-switch jumps modulo 2*pi/5, retaining current target angle.

    Adjacent true rotor movement must be <36 degrees. With the rule's maximum
    2.09 rad/s, the default 0.25-second maximum gap stays inside that limit.
    Larger gaps or invalid data reset history. An isolated impossible angular
    displacement is rejected without replacing the last valid sample. Prediction
    is disabled for that observation; a continued loss still reaches the same
    maximum-gap reset, measured from the last accepted observation.
    Inter-frame displacement has a .025-radian measurement-noise allowance;
    differentiating noisy image angles without it spuriously resets fast motion.
    A target switch by k*72 degrees is removed only for motion fitting. The final
    predicted angle is anchored to the currently observed target, not an old one.
    """
    def __init__(self, max_gap_s=0.25, max_speed_rad_s=2.5, history_s=7.0,
                 max_residual_rad=0.04, angle_noise_tolerance_rad=0.025):
        if max_gap_s <= 0 or max_speed_rad_s <= 0 or history_s <= 0 or max_residual_rad <= 0:
            raise ValueError("tracker limits must be positive")
        if max_gap_s * max_speed_rad_s >= math.pi / 5:
            raise ValueError("gap and speed limits violate five-fold unwrap sampling bound")
        if not np.isfinite(angle_noise_tolerance_rad) or not 0 <= angle_noise_tolerance_rad < .1:
            raise ValueError("angle noise tolerance must lie in [0,.1) radians")
        self.max_gap_s = max_gap_s
        self.max_speed = max_speed_rad_s
        self.history_s = history_s
        self.max_residual = max_residual_rad
        self.angle_noise_tolerance = angle_noise_tolerance_rad
        self.samples = deque()
        self.latest_angle = None
        self.last_reset_reason = "initial"
        self.reset_count = 0
        self.prediction_diagnostics = {}
        self.last_update_accepted = False
        self.last_update_reason = 'initial'
        self.rejected_observations = 0

    def reset(self, reason="manual"):
        self.reset_count += 1
        self.samples.clear()
        self.latest_angle = None
        self.last_reset_reason = reason
        self.last_update_accepted = False
        self.last_update_reason = 'reset: '+reason

    def update(self, timestamp_s, angle_rad):
        """Add a measurement; return True iff it extends a valid history."""
        self.last_update_accepted = False
        t, angle = float(timestamp_s), float(angle_rad)
        if not np.isfinite([t, angle]).all():
            self.reset("non-finite observation")
            return False
        continuing = bool(self.samples)
        if self.samples:
            dt = t - self.samples[-1][0]
            if (dt <= 0 or dt > self.max_gap_s
                    or dt*self.max_speed+self.angle_noise_tolerance >= math.pi/5):
                self.reset("non-monotonic timestamp or observation gap")
                continuing = False
            else:
                d = math.atan2(math.sin(5*(angle-self.latest_angle)),
                               math.cos(5*(angle-self.latest_angle))) / 5
                # Compare displacement, not a noisy per-frame derivative. The
                # tolerance is for a difference of two measured angles, not an
                # extra physical angular speed. The separate sampling bound
                # above still forbids ambiguous long-gap modulo continuation.
                if abs(d) > self.max_speed*dt+self.angle_noise_tolerance:
                    # Reject this observation rather than seed a new history
                    # with a point that just failed the displacement gate.
                    self.rejected_observations += 1
                    self.last_update_reason = 'angular outlier rejected'
                    return False
        phase = self.samples[-1][1] + d if self.samples else angle
        self.samples.append((t, phase))
        self.latest_angle = angle
        self.last_update_accepted = True
        self.last_update_reason = 'accepted' if continuing else 'accepted new history'
        while self.samples and t-self.samples[0][0] > self.history_s:
            self.samples.popleft()
        return continuing

    def predict(self, horizon_s, mode="small"):
        """Return prediction dict, or None until a checked model is available.

        horizon_s combines measured capture/control delay and projectile flight
        time. It must be nonnegative and at most 1 second for this baseline.
        Predictions are conditional: switching lamps, occlusion, or a new stage
        invalidates an old command. The caller must revalidate the current target
        at actuation time. No hit or stage-completion claim follows from a fit.
        """
        h = float(horizon_s)
        if not np.isfinite(h) or not 0 <= h <= 1.0:
            raise ValueError("prediction horizon must lie in [0, 1] seconds")
        if mode not in ("small", "big"):
            raise ValueError("mode must be small or big")
        self.prediction_diagnostics = dict(reason='insufficient_samples', samples=len(self.samples),
                                           span_s=0. if not self.samples else self.samples[-1][0]-self.samples[0][0])
        if self.samples and not self.last_update_accepted:
            self.prediction_diagnostics['reason'] = 'current_observation_rejected'
            return None
        if len(self.samples) < 8:
            return None
        data = np.array(self.samples)
        t = data[:, 0] - data[0, 0]
        y = data[:, 1] - data[0, 1]
        if t[-1] < 0.3:
            self.prediction_diagnostics['reason']='insufficient_span'
            return None
        slope = float(np.dot(t-t.mean(), y-y.mean()) / np.dot(t-t.mean(), t-t.mean()))
        direction = 1 if slope >= 0 else -1
        if mode == "small":
            speed = direction * math.pi / 3
            fit = speed*t
            residual = float(np.sqrt(np.mean(((y-fit)-(y-fit).mean())**2)))
            self.prediction_diagnostics.update(reason='small_fit_rejected', residual_rad=residual,slope_rad_s=slope)
            if abs(slope-speed) > 0.15 or residual > self.max_residual:
                return None
            delta = speed*h
            self.prediction_diagnostics['reason']='ready'
            return dict(angle_rad=self.latest_angle+delta, delta_rad=delta,
                        speed_rad_s=speed, residual_rad=residual,
                        samples=len(t), model="small", direction=direction)
        # The known narrow frequency/amplitude bounds allow short-horizon fits
        # before a full cycle. A 3.5s hard minimum deadlocked when a 3s target
        # switch caused visual loss. Short windows require an independent held-
        # out tail and agreement of two fits before they can authorize prediction.
        if len(t) < 30 or t[-1] < 1.5:
            self.prediction_diagnostics['reason']='big_insufficient_history'
            return None
        model = _fit_big(t, direction*y)
        self.prediction_diagnostics.update(reason='big_fit_residual',**model)
        if model["residual_rad"] > self.max_residual:
            return None
        validated_horizon = 1.0
        if t[-1] < 3.5:
            validated_horizon = .35
            if h > validated_horizon:
                self.prediction_diagnostics['reason']='prediction_horizon_exceeded'
                return None
            train = t <= t[-1]-.25
            if np.count_nonzero(train) < 15 or t[train][-1] < 1.0:
                self.prediction_diagnostics['reason']='short_window_insufficient_train'
                return None
            earlier = _fit_big(t[train], direction*y[train])
            if earlier["residual_rad"] > self.max_residual:
                self.prediction_diagnostics['reason']='short_window_train_residual'
                return None
            offset = float(np.mean(direction*y[train]-_big_angle(earlier, t[train])))
            validation = float(np.sqrt(np.mean((direction*y[~train]-offset-_big_angle(earlier, t[~train]))**2)))
            now = t[-1]
            full_delta = float(_big_angle(model, now+.35)-_big_angle(model, now))
            earlier_delta = float(_big_angle(earlier, now+.35)-_big_angle(earlier, now))
            stability = abs(full_delta-earlier_delta)
            self.prediction_diagnostics.update(reason='short_window_validation_rejected',
                                              validation_rad=validation, stability_rad=stability)
            if validation > self.max_residual or stability > .03:
                return None
            model["validation_holdout_rad"] = validation
            model["prediction_stability_rad"] = stability
        a, w, phi = model["a"], model["omega"], model["phase"]
        now = t[-1]
        delta = direction*((2.090-a)*h + a/w*(math.cos(w*now+phi)-math.cos(w*(now+h)+phi)))
        speed = direction*((2.090-a)+a*math.sin(w*now+phi))
        self.prediction_diagnostics['reason']='ready'
        return dict(angle_rad=self.latest_angle+delta, delta_rad=delta,
                    speed_rad_s=speed, samples=len(t), model="big",
                    direction=direction, validated_horizon_s=validated_horizon, **model)


def _big_angle(model, t):
    """Positive-direction integrated model relative to its first timestamp."""
    a, w, phi = model["a"], model["omega"], model["phase"]
    return (2.090-a)*t+a/w*(math.cos(phi)-np.cos(w*t+phi))


def _fit_big(t, y):
    """Fit the INTEGRATED positive-speed rule model using only observations.

    For each omega and phase, amplitude and intercept have a linear least-square
    solution. Constrain amplitude to the rule interval, then refine the best
    frequency and phase. This avoids adding a scipy dependency.
    """
    target = y - 2.090*t
    yc = target-target.mean()
    best = None
    w_lo, w_hi = 1.884, 2.000
    phases = np.linspace(-math.pi, math.pi, 97, endpoint=False)
    for iteration in range(5):
        ws = np.linspace(w_lo, w_hi, 25)
        for w in ws:
            H = -t[None, :] + (np.cos(phases[:, None])-np.cos(w*t[None, :]+phases[:, None]))/w
            Hc = H-H.mean(axis=1, keepdims=True)
            amplitudes = np.clip((Hc @ yc)/np.maximum(np.sum(Hc*Hc, axis=1), 1e-15), .780, 1.045)
            error = np.sqrt(np.mean((yc[None, :]-amplitudes[:, None]*Hc)**2, axis=1))
            i = int(np.argmin(error))
            result = dict(a=float(amplitudes[i]), omega=float(w), phase=float(phases[i]),
                          residual_rad=float(error[i]))
            if best is None or result["residual_rad"] < best["residual_rad"]:
                best = result
        dw = (w_hi-w_lo)/(len(ws)-1)
        dphi = 2*math.pi/97 if iteration == 0 else (phases[-1]-phases[0])/(len(phases)-1)
        # Frequency and phase are correlated. Keep several coarse cells around
        # both values so phase quantization cannot exclude the true frequency.
        w_lo, w_hi = max(1.884, best["omega"]-4*dw), min(2.000, best["omega"]+4*dw)
        phases = np.linspace(best["phase"]-2*dphi, best["phase"]+2*dphi, 25)
    return best
