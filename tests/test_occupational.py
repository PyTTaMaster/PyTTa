"""
Tests for pytta.occupational with the criteria of NR 15, Annexes 1 and 2,
and of NHO 01. Each test pins one rule.
"""
import unittest

import numpy as np

from pytta import occupational as occ


class TestOccupational(unittest.TestCase):

    def test_nr15_times_come_from_its_table(self):
        # 8 h at 85, 7 h at 86 and 4 h at 90 dB(A). 97 dB(A) is not in the
        # table and takes the time of 98. Nothing is allowed above 115.
        times = [occ.nr15_time(L) for L in (84, 85, 86, 90, 97, 115, 116)]
        self.assertEqual(times, [np.inf, 480., 420., 240., 75., 7., 0.])

    def test_nr15_combines_exposures_by_fractions(self):
        # 4 h at 90 and 2 h at 95 dB(A) are 1 + 1 = 2, over the limit.
        self.assertEqual(occ.nr15_dose([90, 95, 80], [240, 120, 120]), 2.)

    def test_nho01_halves_the_time_every_3_dB(self):
        # Table 1: 480 min at 85, 240 at 88, 380.97 at 86, which also
        # holds for 85.2. Below 80 the exposure does not count.
        self.assertEqual(occ.nho01_time(88), 240.)
        self.assertAlmostEqual(occ.nho01_time(85.2), 380.97, delta=0.01)
        self.assertEqual(occ.nho01_time(79.9), np.inf)
        self.assertEqual(occ.nho01_time(116), 0.)

    def test_the_two_criteria_disagree(self):
        # 8 h at 90 dB(A): twice the time allowed by NR 15, and 317 % of
        # dose by NHO 01.
        self.assertEqual(occ.nr15_dose([90], [480]), 2.)
        self.assertAlmostEqual(occ.nho01_dose([90], [480]), 317.5, places=1)

    def test_dose_exposure_level_and_normalized_level(self):
        # 4 h at 88 dB(A) fill the dose: 100 %. Over the 4 h worked NE is
        # 88 dB(A), and normalized to 8 h it is 85, the limit. The dose
        # comes back from NE.
        dose = occ.nho01_dose([88], [240])
        self.assertAlmostEqual(dose, 100.)
        NE = occ.exposure_level(dose, 240)
        self.assertAlmostEqual(NE, 88.01, places=2)
        NEN = occ.normalized_exposure_level(NE, 240)
        self.assertAlmostEqual(NEN, 85.0, places=2)
        self.assertAlmostEqual(occ.dose_from_level(NE, 240), 100., places=0)
        self.assertEqual(occ.nho01_judgement(84.), 'above the action level')
        self.assertEqual(occ.nho01_judgement(82.), 'acceptable')
        self.assertEqual(occ.nho01_judgement(85.1), 'above the limit')

    def test_impact_peaks_by_number_of_impacts(self):
        # Np = 160 - 10 lg(n): 130 dB for 1000 impacts and 120 dB for
        # 10 000, with the ceiling of 140 dB and the action level 3 dB
        # below.
        self.assertEqual(occ.impact_peak_limit(1000), (130., 127.))
        self.assertEqual(occ.impact_peak_limit(10000), (120., 117.))
        self.assertEqual(occ.impact_peak_limit(10), (140., 137.))
        with self.assertRaises(ValueError):
            occ.impact_peak_limit(10001)


if __name__ == '__main__':
    unittest.main()
