# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution noise for the expert demonstrations, in the style of DART (Laskey et al., 2017).

While the expert's knife approaches and settles, its commands are offset sideways on the board's plane. The recorded
labels stay the clean plan, so a policy learns the way back to the plan from states the clean demonstrations never
reach. tofu_policy_episodes.py applies this with --dart-sigma-mm. The pure parts live here, so they test without the
simulator.
"""

import numpy as np

# The offset draws from a generator of its own, so the episode's layout (tofu_policy_episodes.draw) is the same with
# the noise on or off.
RNG_TAG = 0xDA27


def min_jerk(u):
    """The minimum-jerk blend s(u) = 10u^3 - 15u^4 + 6u^5 on [0, 1], clipped to it.

    This is the blend of tofu_og_cut.min_jerk. It is repeated here so that this module imports without the simulator.

    Args:
        u: the normalised time.

    Returns:
        The blend: 0 at u = 0 and exactly 1 at u = 1, with zero slope and curvature at both ends.
    """
    u = min(max(float(u), 0.0), 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def settle_weight(i, n):
    """The weight of the i-th of the n settle steps: 1 - s(i/n), so the last step weighs exactly 0.

    The weight falls from 1 to 0 over the settle, so the hand's last command before the cook is the clean plan's.

    Args:
        i: the step, counted from 1.
        n: the number of settle steps.

    Returns:
        The weight, between 0 and 1.

    Raises:
        ValueError: if i is outside 1..n.
    """
    if not 1 <= i <= n:
        raise ValueError(f"settle step {i} is outside 1..{n}")
    return 1.0 - min_jerk(i / n)


class DartNoise:
    """A sideways offset on the board's plane: a knot every ``tau`` seconds, joined by minimum-jerk blends.

    The knots come from one generator, in order, so the path depends on the seed alone, however the steps of an
    episode fall. Knot 0 is zero, so the offset starts where the clean plan starts. Knot j >= 1 is N(0, sigma^2) on
    each axis, cut to +-clip. The blend between knots keeps each axis below 1.875 * 2 * clip / tau (0.31 m/s at
    clip 25 mm and tau 0.3 s), which is 2.6 mm per physics step at 120 Hz. A fresh draw every step would not do: with
    sigma 10 mm and tau 0.3 s, the offset would change by about 2.3 mm per step at 120 Hz, and the arm would shake.
    """

    def __init__(self, seed, sigma_m, tau_s, clip_m):
        """Args:
            seed: the episode's seed; the generator is default_rng([seed, RNG_TAG]).
            sigma_m: the standard deviation of a knot's draw [m].
            tau_s: the spacing of the knots [s].
            clip_m: the cut on each axis of a knot [m].

        Raises:
            ValueError: if any of the three is not positive.
        """
        if sigma_m <= 0.0 or tau_s <= 0.0 or clip_m <= 0.0:
            raise ValueError("sigma, tau and clip must be positive")
        self.sigma, self.tau, self.clip = float(sigma_m), float(tau_s), float(clip_m)
        self.rng = np.random.default_rng([int(seed), RNG_TAG])
        self._raw = [np.zeros(2)]
        self._knots = [np.zeros(2)]

    def _extend(self, j):
        while len(self._knots) <= j:
            raw = self.rng.normal(0.0, self.sigma, 2)
            self._raw.append(raw)
            self._knots.append(np.clip(raw, -self.clip, self.clip))

    def raw_knot(self, j):
        """The j-th draw before the cut [m]: the N(0, sigma^2) sample of knot j, and zero for j = 0."""
        self._extend(j)
        return self._raw[j].copy()

    def knot(self, j):
        """The j-th knot [m], on x and y: zero for j = 0, otherwise the j-th draw cut to +-clip."""
        self._extend(j)
        return self._knots[j].copy()

    def offset(self, t):
        """The offset [m] ``t`` seconds after the anchor: a minimum-jerk blend between the two knots around ``t``.

        Args:
            t: the time since the anchor [s]; a negative time reads as the anchor.

        Returns:
            A (2,) array, the x and y offsets.
        """
        t = max(float(t), 0.0)
        j = int(t // self.tau)
        a, b = self.knot(j), self.knot(j + 1)
        return a + (b - a) * min_jerk((t - j * self.tau) / self.tau)


def step_offset(noise, weight, t):
    """The x and y offset one command step adds: ``weight`` times the path ``t`` seconds after the anchor.

    Args:
        noise: a DartNoise, or None when the noise is off.
        weight: the step's weight in [0, 1]: 1 while the knife approaches and holds the approach's settle, falling to
            0 over the second settle, and 0 for the cook and the lift.
        t: the time since the anchor [s].

    Returns:
        A (2,) array. A zero weight returns zeros without asking the generator for anything.
    """
    if noise is None or weight == 0.0:
        return np.zeros(2)
    return float(weight) * noise.offset(t)


def shifted(T, offset):
    """A copy of the pose ``T`` moved by ``offset`` [m] along world x and y; the rotation is kept.

    The hand and the knife are moved by the same world offset. The knife is K = E·K_in_E with E the hand, so moving K
    and E by one offset keeps the knife where the clean plan has it in the hand.

    Args:
        T: a 4x4 pose, world frame.
        offset: the (x, y) offset [m].

    Returns:
        A new 4x4 float64 array.
    """
    out = np.array(T, dtype=np.float64, copy=True)
    out[0, 3] += float(offset[0])
    out[1, 3] += float(offset[1])
    return out


def clean_start(measured, offset):
    """The knife pose the clean plan was at, given the pose just measured and the offset the last step added.

    The measured knife carries that offset. Taking it back out gives the pose the plan had, so the second approach
    starts there, and its labels run from where the plan does rather than from the displaced knife.

    Args:
        measured: the knife's measured 4x4 pose, world frame.
        offset: the (x, y) offset that the last command step added [m].

    Returns:
        A new 4x4 float64 array.
    """
    return shifted(measured, -np.asarray(offset, dtype=np.float64))
