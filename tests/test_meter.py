"""
Tests for pytta.meter, the block-based sound level meter and its event
logger, with simulated signals. Each test pins one rule.
"""
import unittest

import numpy as np
import scipy.signal as ss

from pytta import meter

FS = 48000


def tone(duration, rms=1., frequency=1000.):
    t = np.arange(int(duration * FS)) / FS
    return np.sqrt(2) * rms * np.sin(2 * np.pi * frequency * t)


def feed(levelMeter, signal, block=4800, logger=None):
    for start in range(0, signal.size, block):
        levels = levelMeter.process(signal[start:start + block])
        if logger is not None:
            logger.update(levels)
    return levelMeter


class TestMeter(unittest.TestCase):

    def test_weightings_at_the_tabulated_frequencies(self):
        # IEC 61672-1, Table 3: A is -19.1 dB at 100 Hz and +1.0 dB at
        # 4 kHz, C is -0.3 dB at 100 Hz, and both are 0 dB at 1 kHz.
        for weighting, frequency, expected in (
                ('A', 1000., 0.0), ('A', 100., -19.1), ('A', 4000., 1.0),
                ('C', 1000., 0.0), ('C', 100., -0.3), ('Z', 100., 0.0)):
            _, response = ss.sosfreqz(meter.weighting_filter(FS, weighting),
                                      [frequency], fs=FS)
            self.assertAlmostEqual(20 * np.log10(abs(response[0])),
                                   expected, delta=0.1)

    def test_one_pascal_reads_94_dB_in_blocks_of_any_size(self):
        # 1 Pa rms at 1 kHz: 93.98 dB for the Fast level, the equivalent
        # level and the maximum, and 3 dB more for the peak, which the
        # weighting filter overshoots by 0.2 dB when the tone starts.
        # Blocks of 100 ms and of 7 ms give the same as one block.
        signal = tone(3.)
        whole = feed(meter.LevelMeter(FS), signal, block=signal.size)
        for block in (4800, 337):
            parts = feed(meter.LevelMeter(FS), signal, block=block)
            for name in ('fast', 'slow', 'leq', 'maximum', 'peak'):
                self.assertAlmostEqual(getattr(parts, name),
                                       getattr(whole, name), places=6)
        self.assertAlmostEqual(whole.fast, 93.98, delta=0.02)
        self.assertAlmostEqual(whole.leq, 93.98, delta=0.02)
        self.assertAlmostEqual(whole.peak, 96.99, delta=0.2)
        self.assertAlmostEqual(whole.duration, 3.)
        halved = feed(meter.LevelMeter(FS, calibration=0.5), signal)
        self.assertAlmostEqual(halved.leq, 93.98 - 6.02, delta=0.02)

    def test_fast_and_slow_fall_at_their_rates(self):
        # After the sound stops, the level falls 4.34 / tau dB per
        # second: 34.7 dB/s with Fast and 4.3 dB/s with Slow.
        levelMeter = feed(meter.LevelMeter(FS, 'Z'), tone(2.))
        fast, slow = levelMeter.fast, levelMeter.slow
        levelMeter.process(np.zeros(FS // 2))
        self.assertAlmostEqual(fast - levelMeter.fast, 34.74 / 2, delta=0.1)
        self.assertAlmostEqual(slow - levelMeter.slow, 4.343 / 2, delta=0.1)

    def test_percentile_levels_of_two_plateaus(self):
        # Half of the time near 94 dB and half near 74 dB: L10 is the
        # loud one, L90 the quiet one, and the equivalent level is 3 dB
        # below the loud one.
        signal = np.r_[tone(10.), tone(10., rms=0.1)]
        levelMeter = feed(meter.LevelMeter(FS), signal)
        self.assertAlmostEqual(levelMeter.percentile(10), 94., delta=0.2)
        self.assertAlmostEqual(levelMeter.percentile(90), 74., delta=0.2)
        self.assertAlmostEqual(levelMeter.leq, 94. - 2.97, delta=0.1)

    def test_events_above_a_threshold(self):
        # Two bursts of 94 dB, of 2 s and of 4 s, in a background of
        # 54 dB, and one of 0.3 s that is too short to count. A burst of
        # 94 dB for 2 s has a sound exposure level of 94 + 10 lg(2) = 97.
        # The Fast level takes 14 / 34.7 = 0.4 s to fall from 94 dB to the
        # threshold, so the event of 2 s lasts 2.4 s.
        quiet = tone(3., rms=0.01)
        signal = np.r_[quiet, tone(2.), quiet, tone(0.3), quiet, tone(4.),
                       quiet]
        logger = meter.EventLogger(threshold=80., minDuration=1.)
        feed(meter.LevelMeter(FS), signal, block=480, logger=logger)
        logger.finish()
        self.assertEqual(len(logger.events), 2)
        first, second = logger.events
        self.assertAlmostEqual(first['start'], 3., delta=0.05)
        self.assertAlmostEqual(first['duration'], 2.4, delta=0.05)
        self.assertAlmostEqual(first['maximum'], 94., delta=0.1)
        self.assertAlmostEqual(first['sel'], 97., delta=0.1)
        self.assertAlmostEqual(second['sel'], 100., delta=0.1)

    def test_monitor_feeds_the_meter_from_stream_blocks(self):
        # The monitor takes the blocks as a stream hands them over,
        # (frames, channels), and measures the channel asked.
        levelMeter = meter.LevelMeter(FS)
        monitor = meter.SoundLevelMonitor(levelMeter, channel=1,
                                          display=False)
        monitor.setup()
        signal = np.stack([np.zeros(FS), tone(1.)], axis=1)
        for start in range(0, FS, 512):
            block = signal[start:start + 512]
            monitor.callback(block.shape[0], block)
        monitor.tear_down()
        self.assertAlmostEqual(levelMeter.leq, 93.98, delta=0.02)


if __name__ == '__main__':
    unittest.main()
