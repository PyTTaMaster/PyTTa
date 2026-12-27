"""
Tests for pytta.nbr10151 with the rules of ABNT NBR 10151:2000. Each test
pins one rule.
"""
import unittest

from pytta import nbr10151


class TestNBR10151(unittest.TestCase):

    def test_corrected_level_for_each_character_of_the_noise(self):
        # 5.4: LAeq alone; LAeq + 5 with tones; LAFmax + 5 for impulses;
        # the higher of the two for both. Levels go to the nearest whole
        # number first.
        self.assertEqual(nbr10151.corrected_level(52.4), 52.)
        self.assertEqual(nbr10151.corrected_level(52.5, tonal=True), 58.)
        self.assertEqual(nbr10151.corrected_level(52., 61., impulsive=True),
                         66.)
        self.assertEqual(nbr10151.corrected_level(52., 55., impulsive=True,
                                                  tonal=True), 60.)
        with self.assertRaises(ValueError):
            nbr10151.corrected_level(52., impulsive=True)

    def test_criterion_level_by_area_period_and_window(self):
        # Table 1: a mixed, mainly residential area has 55 dB(A) by day
        # and 50 at night. Indoors it loses 10 with the window open and 15
        # with it closed.
        self.assertEqual(nbr10151.criterion_level('mixed_residential'), 55.)
        self.assertEqual(
            nbr10151.criterion_level('mixed_residential', 'night'), 50.)
        self.assertEqual(nbr10151.criterion_level(
            'mixed_residential', 'night', indoors='open'), 40.)
        self.assertEqual(nbr10151.criterion_level(
            'mixed_residential', 'night', indoors='closed'), 35.)

    def test_ambient_noise_above_the_table_becomes_the_criterion(self):
        # 6.2.4: with 58 dB(A) of ambient noise the criterion of 50 turns
        # into 58, and an ambient noise below the table changes nothing.
        self.assertEqual(nbr10151.criterion_level(
            'mixed_residential', 'night', Lra=58.), 58.)
        self.assertEqual(nbr10151.criterion_level(
            'mixed_residential', 'night', Lra=44.), 50.)

    def test_assessment_and_the_level_from_readings(self):
        # Annex A: readings of 60 and 70 dB(A) give 67.4 dB(A), which is
        # 67 for the assessment, 7 above the 60 of a commercial area.
        LAeq = nbr10151.laeq_from_readings([60., 70.])
        self.assertAlmostEqual(LAeq, 67.404, places=3)
        result = nbr10151.assess(LAeq, 'mixed_commercial')
        self.assertEqual((result['Lc'], result['NCA'], result['excess']),
                         (67., 60., 7.))
        self.assertFalse(result['complies'])
        self.assertTrue(nbr10151.assess(60.4, 'mixed_commercial')['complies'])


if __name__ == '__main__':
    unittest.main()
