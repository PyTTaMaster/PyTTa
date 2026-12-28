"""
Tests for pytta.edu.measure, the first room measurement of the
laboratory. Each test pins one rule.
"""
import sys
import types
import unittest
from unittest import mock

import numpy as np
import scipy.signal as ss

from pytta.edu import auralization, measure

FS = 16000
SPEED = measure.speed_of_sound(**measure.CONDITIONS)


class TestMeasure(unittest.TestCase):

    def test_speed_of_sound_from_the_readings_of_the_air(self):
        # Dry air at 20 degrees: (1.4 R T / M)^(1/2) = 343.2 m/s, and
        # 0.6 m/s more for each degree. At 20 degrees and 50 % the
        # vapour is 1.15 % of the air and the speed 343.9 m/s; the
        # saturation pressure there is 2.34 kPa. From dry to saturated
        # air the speed rises 1.3 m/s.
        dry = measure.speed_of_sound(20., 0.)
        self.assertAlmostEqual(dry, 343.24, delta=0.02)
        self.assertAlmostEqual(measure.speed_of_sound(21., 0.) - dry, 0.585,
                               delta=0.005)
        self.assertAlmostEqual(measure.speed_of_sound(20., 50.), 343.87,
                               delta=0.02)
        self.assertAlmostEqual(measure.speed_of_sound(20., 100.) - dry,
                               1.28, delta=0.02)
        saturation = 101325. * 10**(-6.8346 * (273.16 / 293.15)**1.261
                                    + 4.6151)
        self.assertAlmostEqual(saturation, 2339., delta=5.)
        # Lower pressure with the same humidity: more vapour, faster.
        self.assertGreater(measure.speed_of_sound(20., 50., 90000.),
                           measure.speed_of_sound(20., 50., 101325.))
        # The warm and humid day of the simulated room.
        self.assertAlmostEqual(SPEED, 347.94, delta=0.05)

    def test_deconvolution_gives_back_a_known_system(self):
        # A system that delays by 100 samples with a gain of 0.5 and adds
        # an echo of 0.2 at 400.
        excitation = measure.sweep(FS, 2.)
        self.assertAlmostEqual(np.max(np.abs(excitation)), 1., places=2)
        system = np.zeros(2000)
        system[100], system[400] = 0.5, 0.2
        ir = measure.deconvolve(ss.fftconvolve(excitation, system),
                                excitation, FS)
        self.assertEqual(int(np.argmax(np.abs(ir))), 100)
        # The response exists in the band of the sweep only, 50 Hz to
        # 7.2 kHz of the 8 kHz there are, so an impulse reads as that
        # fraction of itself.
        band = (7200. - 50.) / 8000.
        self.assertAlmostEqual(ir[100], 0.5 * band, delta=0.01)
        self.assertAlmostEqual(ir[400], 0.2 * band, delta=0.01)
        self.assertLess(np.max(np.abs(ir[1000:])), 0.02)

    def test_simulated_measurement_reads_the_room(self):
        card = measure.measure(simulate=True, samplingRate=FS,
                               loopback=True)
        result = measure.measure(simulate=True, samplingRate=FS,
                                 reference=card)
        self.assertTrue(result['simulated'])
        ir = result['ir']
        # Direct sound after 3.04 m: 8.7 ms, with the card taken out.
        distance = np.linalg.norm(np.subtract(measure.ROOM['receiver'],
                                              measure.ROOM['source']))
        self.assertAlmostEqual(result['latency'], distance / SPEED,
                               delta=2e-4)
        # The reverberation time is that of the simulated room in the
        # band of the sweep: sweep, noise and deconvolution do not
        # change it.
        true = auralization.image_source_ir(
            measure.ROOM['dimensions'], measure.ROOM['source'],
            measure.ROOM['receiver'], measure.ROOM['alpha'], FS, 1.5,
            speedOfSound=SPEED)
        spectrum = np.fft.rfft(true)
        frequency = np.fft.rfftfreq(true.size, 1 / FS)
        spectrum[(frequency < 50.) | (frequency > 7200.)] = 0.
        inBand = np.fft.irfft(spectrum, true.size)
        self.assertAlmostEqual(
            auralization.decay_time(ir[:int(1.2 * FS)], FS),
            auralization.decay_time(inBand[:int(1.2 * FS)], FS), delta=0.02)
        self.assertGreater(measure.dynamic_range(ir), 45.)

    def test_loopback_takes_the_sound_card_out(self):
        # The loopback reads the latency of the card, 12 ms in the
        # simulation. Without it as a reference the direct sound of the
        # room comes late by that much, and with it at its own time.
        card = measure.measure(simulate=True, samplingRate=FS,
                               loopback=True)
        self.assertAlmostEqual(card['latency'], measure.LATENCY,
                               delta=1e-4)
        distance = np.linalg.norm(np.subtract(measure.ROOM['receiver'],
                                              measure.ROOM['source']))
        raw = measure.measure(simulate=True, samplingRate=FS)
        self.assertAlmostEqual(raw['latency'],
                               measure.LATENCY + distance / SPEED, delta=2e-4)
        clean = measure.measure(simulate=True, samplingRate=FS,
                                reference=card)
        self.assertAlmostEqual(clean['latency'], distance / SPEED,
                               delta=2e-4)
        with self.assertRaises(ValueError):
            measure.measure(simulate=True, samplingRate=FS, duration=1.,
                            reference=card)

    def test_decay_curve_of_an_exponential_decay(self):
        # Energy that falls 60 dB in 0.5 s: the curve is a line with
        # that slope.
        time = np.arange(FS) / FS
        rng = np.random.default_rng(0)
        ir = rng.standard_normal(FS) * 10**(-3 * time / 0.5)
        curve = measure.decay_curve(ir)
        self.assertEqual(curve[0], 0.)
        slope = np.polyfit(time[800:3200], curve[800:3200], 1)[0]
        self.assertAlmostEqual(-60 / slope, 0.5, delta=0.03)

    def test_sound_card_is_used_when_there_is_one(self):
        # A sound card that returns what it plays, 64 samples late.
        def playrec(played, samplingRate, channels, device, blocking):
            return np.concatenate([np.zeros(64), played[:-64]])[:, None]
        fake = types.SimpleNamespace(playrec=playrec)
        with mock.patch.dict(sys.modules, {'sounddevice': fake}):
            result = measure.measure(samplingRate=FS, duration=1.,
                                     tail=0.5)
        self.assertFalse(result['simulated'])
        self.assertEqual(int(np.argmax(np.abs(result['ir']))), 64)

    def test_falls_back_to_the_simulated_room_and_says_why(self):
        def playrec(*arguments, **options):
            raise OSError('no device')
        fake = types.SimpleNamespace(playrec=playrec)
        with mock.patch.dict(sys.modules, {'sounddevice': fake}):
            result = measure.measure(samplingRate=FS, duration=1.,
                                     tail=1.)
        self.assertTrue(result['simulated'])
        self.assertIn('no device', result['reason'])


if __name__ == '__main__':
    unittest.main()
