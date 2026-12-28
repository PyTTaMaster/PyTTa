"""
Tests for pytta.edu.boxes against the transfer functions of Small for
sealed and vented boxes. Each test pins one rule.
"""
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta.edu import boxes

FS, QES, QMS, VAS, SD, RE = 40., 0.42, 4.0, 0.060, 0.022, 6.


def driver():
    return boxes.driver_elements(FS, QES, QMS, VAS, SD, RE)


class TestBoxes(unittest.TestCase):

    def test_elements_resonate_at_fs_with_the_quality_factors_given(self):
        d = driver()
        ws = 2 * np.pi * FS
        self.assertAlmostEqual(1 / np.sqrt(d['Mas'] * d['Cas']), ws)
        self.assertAlmostEqual(ws * d['Mas'] / d['Rae'], QES)
        self.assertAlmostEqual(ws * d['Mas'] / d['Ras'], QMS)
        self.assertAlmostEqual(d['Qts'], QES * QMS / (QES + QMS))
        # Bl^2 / (Re Sd^2) is the electrical damping.
        self.assertAlmostEqual(d['Bl'] ** 2 / (RE * SD ** 2), d['Rae'])

    def test_sealed_box_is_a_second_order_high_pass(self):
        # fc = fs (1 + a)^(1/2) and Qtc = Qts (1 + a)^(1/2). With
        # Vb = Vas / 3 both double: 80 Hz and Qtc = 0.76.
        d = driver()
        fc, Qtc = boxes.sealed_alignment(FS, d['Qts'], VAS, VAS / 3)
        self.assertAlmostEqual(fc, 80.)
        self.assertAlmostEqual(Qtc, 2 * d['Qts'])
        f = np.array([20., 80., 300.])
        s = 1j * f / fc
        expected = s ** 2 / (s ** 2 + s / Qtc + 1)
        result = boxes.box_response(f, d, VAS / 3)
        np.testing.assert_allclose(result['response'], expected, rtol=1e-9)
        # At fc the level is 20 lg(Qtc) above the passband.
        self.assertAlmostEqual(abs(result['response'][1]), Qtc)

    def test_vented_box_in_the_butterworth_alignment(self):
        # Qts = 0.383, Vb = Vas / 1.414 and fb = fs, with no losses: the
        # response is the fourth-order Butterworth high-pass,
        # |G|^2 = 1 / (1 + (fs / f)^8), 3 dB down at fs.
        Qts = 0.383
        d = boxes.driver_elements(FS, Qts, 1e9, VAS, SD, RE)
        f = np.array([20., 40., 60., 160.])
        result = boxes.box_response(f, d, VAS / 1.4142, fb=FS)
        expected = 1 / np.sqrt(1 + (FS / f) ** 8)
        np.testing.assert_allclose(np.abs(result['response']), expected,
                                   rtol=3e-3)
        self.assertAlmostEqual(
            20 * np.log10(abs(result['response'][1])), -3.01, delta=0.03)

    def test_port_takes_over_at_the_tuning_frequency(self):
        # At fb the cone hardly moves and the port radiates: the
        # excursion has its minimum there, and the impedance too.
        d = driver()
        f = np.linspace(15., 120., 2101)
        result = boxes.box_response(f, d, 0.042, fb=38.)
        between = (f > 25) & (f < 60)
        dip = f[between][np.argmin(result['excursion'][between])]
        self.assertAlmostEqual(dip, 38., delta=0.3)
        valley = f[between][np.argmin(np.abs(result['impedance'][between]))]
        self.assertAlmostEqual(valley, 38., delta=0.5)
        self.assertAlmostEqual(
            np.min(np.abs(result['impedance'][between])), RE, delta=0.2)
        # A sealed box has no port velocity.
        sealed = boxes.box_response(f, d, 0.042)
        self.assertTrue(np.all(sealed['portVelocity'] == 0))

    def test_port_length_for_a_tuning(self):
        # 42 l tuned to 38 Hz with a port of 35 mm of radius:
        # Map = 1 / (wb^2 Cab), and l = Map pi a^2 / rho - 1.46 a.
        length = boxes.port_length(38., 0.042, 0.035)
        Cab = 0.042 / (1.21 * 343. ** 2)
        Map = 1 / ((2 * np.pi * 38.) ** 2 * Cab)
        self.assertAlmostEqual(
            1.21 * (length + 1.46 * 0.035) / (np.pi * 0.035 ** 2), Map)
        self.assertTrue(0.05 < length < 0.5)

    def test_designer_follows_its_controls(self):
        demo = boxes.BoxDesigner(show=False)
        vented = demo.cutoff
        demo.set('box', 'sealed')
        self.assertGreater(demo.cutoff, 1.3 * vented)
        self.assertIn('Qtc', demo._lines[0][0].get_title())
        # A larger sealed box lowers Qtc: with Qts = 0.38 and Vas = 60 l,
        # 120 l give 0.38 (1.5)^(1/2) = 0.47, an overdamped response.
        demo.set('Vb', 120.)
        self.assertIn('Qtc = 0.47', demo._lines[0][0].get_title())
        demo.close()


if __name__ == '__main__':
    unittest.main()
