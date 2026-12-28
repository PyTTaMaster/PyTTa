"""
Tests for pytta.monitoring. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import monitoring


class TestMonitoring(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_equivalent_and_statistical_levels(self):
        # Half the time at 60 dB and half at 70 dB: 67.40 dB. A gap in
        # the log is left out.
        self.assertAlmostEqual(float(monitoring.equivalent_level(
            [60., 70., np.nan])), 67.404, places=3)
        # Levels from 0 to 100 in steps of 1: L_10 is 90, exceeded a
        # tenth of the time, and L_90 is 10.
        statistics = monitoring.percentile_levels(np.arange(101.))
        self.assertEqual(statistics[10], 90.)
        self.assertEqual(statistics[90], 10.)
        self.assertGreater(statistics[1], statistics[99])

    def test_day_evening_night_level(self):
        # 60 dB all day long: 10 lg((12 + 4 x 10^0.5 + 8 x 10) / 24)
        # = 6.40 dB more.
        self.assertAlmostEqual(monitoring.lden(60., 60., 60.), 66.40,
                               places=2)
        # A night 10 dB quieter than the day weighs as much as it.
        self.assertAlmostEqual(
            monitoring.lden(60., -99., 50.),
            60. + 10 * np.log10(20. / 24.), places=3)
        # Day-night level of a steady 60 dB: 6.40 dB more as well,
        # 10 lg((15 + 90) / 24).
        self.assertAlmostEqual(monitoring.ldn(60., 60.),
                               60. + 10 * np.log10(105. / 24.))

    def test_periods_of_the_day(self):
        # One level for each hour: 50 dB at night, 60 by day, 55 in the
        # evening, with the periods of the directive.
        hours = np.arange(24.) + 0.5
        levels = np.where((hours > 7) & (hours < 19), 60.,
                          np.where((hours > 19) & (hours < 23), 55., 50.))
        periods = monitoring.period_levels(hours, levels)
        self.assertEqual(periods, {'day': 60., 'evening': 55., 'night': 50.})
        # A second day in the same log is folded onto the first.
        again = monitoring.period_levels(np.concatenate([hours, hours + 24]),
                                         np.concatenate([levels, levels]))
        self.assertEqual(again, periods)
        # Evening starting at 20 h: the level of 19 h goes to the day.
        shifted = monitoring.period_levels(hours, levels, eveningStart=20.)
        self.assertLess(shifted['day'], 60.)

    def test_events_above_the_background(self):
        # A background of 40 dB with a passage of 70 dB for 20 s and one
        # of 80 dB for 2 s. Sound exposure: 70 + 10 lg(20) = 83.0 dB.
        time = np.arange(600.)
        levels = np.full(600, 40.)
        levels[100:120] = 70.
        levels[300:302] = 80.
        found = monitoring.events(time, levels, 50.)
        self.assertEqual(len(found), 2)
        self.assertEqual((found[0]['start'], found[0]['end'],
                          found[0]['duration']), (100., 120., 20.))
        self.assertEqual(found[0]['maximum'], 70.)
        self.assertAlmostEqual(found[0]['exposure'], 83.01, places=2)
        self.assertEqual(len(monitoring.events(time, levels, 50.,
                                               minDuration=5.)), 1)

    def test_panel_weighs_the_night(self):
        panel = monitoring.MonitoringPanel(show=False, flights=0., night=0.)
        self.assertEqual(len(panel.events), 0)
        quiet = panel.lden
        self.assertGreater(panel.periods['day'], panel.periods['night'] + 5)
        # Ten aircraft by night move L_den more than ten by day.
        panel.set(flights=10.)
        byDay = panel.lden - quiet
        panel.set(flights=0., night=10.)
        byNight = panel.lden - quiet
        self.assertEqual(len(panel.events), 10)
        self.assertGreater(byNight, byDay + 3.)


if __name__ == '__main__':
    unittest.main()
