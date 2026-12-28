"""
Tests for pytta.edu.steps, the calculations shown step by step. Each test
pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import iso9613_2, occupational
from pytta.edu import steps


class TestSteps(unittest.TestCase):

    def test_field_insulation_shows_what_is_between_levels_and_DnT(self):
        # Two bands. Source room 80 dB; receiving room 40 dB, with the
        # background 20 dB below in the first band and 8 dB below in the
        # second, where Formula (14) gives 39.25 dB; T = 1 s adds 3.01 dB.
        work = steps.field_insulation(
            [[80., 80.], [80., 80.]], [[40., 40.], [40., 40.]],
            [20., 32.], [1., 1.])
        values = work.values
        np.testing.assert_allclose(values['L1'], [80., 80.])
        np.testing.assert_allclose(values['Lsb - Lb'], [20., 8.])
        np.testing.assert_allclose(values['L2'], [40., 39.251], atol=1e-3)
        np.testing.assert_allclose(values['D'], [40., 40.749], atol=1e-3)
        np.testing.assert_allclose(work.result, [43.010, 43.760], atol=1e-3)
        self.assertIn('Formula (14)', work.text())
        self.assertEqual(len(work), 8)

    def test_reverberation_time_lists_each_surface(self):
        # 144 m3; a floor and a ceiling of 48 m2 with 0.02 and 0.6, and
        # 84 m2 of walls with 0.05: A = 0.96 + 28.8 + 4.2 = 33.96 m2, so
        # Sabine gives 0.161 x 144 / 33.96 = 0.683 s.
        work = steps.reverberation_time(144., [48., 48., 84.],
                                        [0.02, 0.6, 0.05],
                                        ['floor', 'ceiling', 'walls'])
        self.assertAlmostEqual(work.values['A(ceiling)'], 28.8)
        self.assertAlmostEqual(work.values['A'], 33.96)
        self.assertAlmostEqual(work.values['T Sabine'], 0.6827, places=4)
        self.assertLess(work.result, work.values['T Sabine'])
        self.assertIn('ceiling', work.text())

    def test_noise_dose_ends_in_the_judgement(self):
        # 4 h at 88 dB(A) and 4 h at 70 dB(A): the first fills the dose
        # and the second does not count. NE = NEN = 85 dB(A), which is at
        # the limit and above the action level.
        work = steps.noise_dose([88., 70.], [240., 240.])
        self.assertAlmostEqual(work.values['dose'], 100.)
        self.assertEqual(work.values['C / T at 70 dB(A)'], 0.)
        self.assertAlmostEqual(work.values['NEN'], 85., places=2)
        self.assertEqual(work.result,
                         occupational.nho01_judgement(work.values['NEN']))

    def test_outdoor_level_term_by_term(self):
        # 100 dB in every band at 100 m over hard ground: 51 dB of
        # divergence, -3 dB of ground effect with both heights low, and
        # the air of 20 degrees and 70 %.
        alpha = iso9613_2.table_alpha(20, 70)
        work = steps.outdoor_level(np.full(8, 100.), 100., alpha)
        self.assertAlmostEqual(work.values['Adiv'], 51.)
        np.testing.assert_allclose(work.values['Aatm'], alpha / 10)
        np.testing.assert_allclose(work.values['Agr'], -3. - 3 * 0.25)
        expected = iso9613_2.a_weighted_level(
            100. - 51. - alpha / 10 + 3.75)
        self.assertAlmostEqual(work.result, expected)

    def test_viewer_shows_one_step_at_a_time(self):
        work = steps.reverberation_time(144., [48., 48.], [0.1, 0.5])
        viewer = steps.StepsViewer(work, show=False)
        self.assertEqual(viewer._text.get_text(), '')
        self.assertEqual(viewer.next(), 1)
        self.assertIn('1.', viewer._text.get_text())
        self.assertNotIn('2.', viewer._text.get_text())
        viewer.all()
        self.assertEqual(viewer.shown, len(work))
        self.assertIn('Eyring', viewer._text.get_text())
        self.assertEqual(viewer.next(), len(work))
        viewer.close()


if __name__ == '__main__':
    unittest.main()
