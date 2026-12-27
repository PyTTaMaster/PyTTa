"""
Tests for pytta.latency. The recording is built from a sum of tones, so
it can be computed exactly at any delay and clock rate. Each test pins
one rule.
"""
import unittest

import numpy as np

from pytta import latency

FS = 8000
RNG = np.random.default_rng(1)
FREQUENCIES = RNG.uniform(200., 3000., 300)
PHASES = RNG.uniform(0., 2 * np.pi, 300)


def played(time):
    time = np.asarray(time, dtype=float)[:, None]
    return np.sum(np.sin(2 * np.pi * FREQUENCIES * time + PHASES), axis=1)


def recording(seconds, lagSamples, ppm=0.):
    # What was played at the time t is recorded at t (1 + d) + L.
    time = np.arange(int(seconds * FS)) / FS
    return played((time - lagSamples / FS) / (1 + ppm * 1e-6))


class TestLatency(unittest.TestCase):

    def test_delay_below_one_sample(self):
        reference = played(np.arange(2 * FS) / FS)
        for lag in (123., 10.3, -40.75):
            found = latency.delay(reference, recording(2.5, lag), FS,
                                  maxDelay=0.05)
            self.assertAlmostEqual(found * FS, lag, delta=0.05)

    def test_latency_and_drift_of_two_clocks(self):
        # 50 ppm over 20 s is 1 ms, 8 samples at 8 kHz.
        reference = played(np.arange(20 * FS) / FS)
        result = latency.clock_drift(reference,
                                     recording(21, 200., ppm=50.), FS,
                                     maxDelay=0.1)
        self.assertAlmostEqual(result['drift'], 50., delta=1.)
        self.assertAlmostEqual(result['latency'] * FS, 200., delta=0.1)
        self.assertLess(result['residual'], 0.1)
        self.assertEqual(result['time'].size, 40)

    def test_same_clock_has_no_drift(self):
        reference = played(np.arange(10 * FS) / FS)
        result = latency.clock_drift(reference, recording(10.5, 64.), FS,
                                     maxDelay=0.1)
        self.assertAlmostEqual(result['drift'], 0., delta=0.5)

    def test_correction_takes_the_drift_out(self):
        reference = played(np.arange(20 * FS) / FS)
        drifted = recording(21, 200., ppm=-120.)
        found = latency.clock_drift(reference, drifted, FS, maxDelay=0.1)
        self.assertAlmostEqual(found['drift'], -120., delta=1.)
        corrected = latency.correct_drift(drifted, found['drift'])
        self.assertEqual(corrected.size, round(21 * FS / (1 - 120e-6)))
        again = latency.clock_drift(reference, corrected, FS, maxDelay=0.1)
        # Half a sample in 21 s is 3 ppm.
        self.assertLess(abs(again['drift']), 4.)


if __name__ == '__main__':
    unittest.main()
