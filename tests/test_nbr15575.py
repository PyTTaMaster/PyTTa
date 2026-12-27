"""
Tests for pytta.nbr15575 with the tables of ABNT NBR 15575:2013, Parts 3, 4
and 5. Each test pins the limits of one table.
"""
import unittest

from pytta import nbr15575


class TestNBR15575(unittest.TestCase):

    def test_wall_between_dwellings(self):
        # Part 4, Table F.10: 40 to 44 M, 45 to 49 I, 50 or more S. With a
        # bedroom on one side every limit is 5 dB higher.
        levels = [nbr15575.airborne_level(D, 'wall_between_units')
                  for D in (39, 40, 44, 45, 49, 50)]
        self.assertEqual(levels, [None, 'M', 'M', 'I', 'I', 'S'])
        self.assertIsNone(nbr15575.airborne_level(
            44, 'wall_between_units_bedroom'))
        self.assertEqual(nbr15575.airborne_level(
            55, 'wall_between_units_bedroom'), 'S')

    def test_impact_of_a_floor_between_dwellings(self):
        # Part 3, Table E.1: 66 to 80 M, 56 to 65 I, 55 or less S. A lower
        # level is better.
        levels = [nbr15575.impact_level(L, 'floor_between_units')
                  for L in (81, 80, 66, 65, 56, 55)]
        self.assertEqual(levels, [None, 'M', 'M', 'I', 'I', 'S'])
        self.assertEqual(nbr15575.impact_level(
            50, 'roof_of_collective_use'), 'I')

    def test_facade_by_noise_class(self):
        # Part 4, Table F.9: 20, 25 and 30 dB in class I, and 5 dB more in
        # each class after it.
        self.assertEqual(nbr15575.facade_level(25, 'I'), 'I')
        self.assertEqual(nbr15575.facade_level(25, 'II'), 'M')
        self.assertIsNone(nbr15575.facade_level(25, 3))
        self.assertEqual(nbr15575.facade_level(40, 'III'), 'S')

    def test_unknown_element_lists_the_options(self):
        with self.assertRaises(ValueError) as error:
            nbr15575.airborne_level(45, 'wall')
        self.assertIn('wall_living_to_circulation', str(error.exception))


if __name__ == '__main__':
    unittest.main()
