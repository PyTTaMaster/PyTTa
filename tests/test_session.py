"""
Tests for pytta.session. Each test pins one rule.
"""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
from scipy.io import wavfile

from pytta import session as sessions


def small():
    session = sessions.Session('Room 12', 'A test.')
    session.add_equipment('mic 1', kind='microphone', serial='A1',
                          sensitivity=0.05, unit='V/Pa')
    session.add_position('S1', 'source', (0., 0., 1.5))
    session.add_position('R1', 'receiver', (3., 4., 1.5))
    session.add_measurement('S1-R1', 'S1', 'R1', data=np.arange(8.),
                            samplingRate=48000, equipment=('mic 1',),
                            conditions={'temperature': 21.5})
    session.set_result('S1-R1', 'T30', 1.42)
    session.set_result('S1-R1', 'T30 by band', [1.6, 1.4, 1.2])
    return session


class TestSession(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_session_is_written_as_plain_files_and_read_back(self):
        session = small()
        with tempfile.TemporaryDirectory() as folder:
            session.save(folder)
            self.assertEqual(sorted(os.listdir(folder)),
                             ['measurement_000.npy', 'session.json'])
            # The text file is ordinary JSON, readable without PyTTa.
            with open(os.path.join(folder, 'session.json')) as file:
                content = json.load(file)
            self.assertEqual(content['equipment']['mic 1']['sensitivity'],
                             0.05)
            back = sessions.Session.load(folder)
        self.assertEqual(back.name, 'Room 12')
        self.assertEqual(back.created, session.created)
        np.testing.assert_array_equal(back.data('S1-R1'), np.arange(8.))
        entry = back.measurements['S1-R1']
        self.assertEqual(entry['results'], {'T30': 1.42,
                                            'T30 by band': [1.6, 1.4, 1.2]})
        self.assertEqual(entry['conditions'], {'temperature': 21.5})
        self.assertEqual(back.positions, session.positions)

    def test_what_is_referred_to_has_to_exist(self):
        session = small()
        with self.assertRaises(ValueError):
            session.add_position('S1', 'source', (1., 1., 1.))
        with self.assertRaises(ValueError):
            session.add_position('X', 'listener', (1., 1., 1.))
        with self.assertRaises(ValueError):
            session.add_measurement('bad', 'S9', 'R1')
        # A receiver is not accepted as a source.
        with self.assertRaises(ValueError):
            session.add_measurement('bad', 'R1', 'R1')
        with self.assertRaises(ValueError):
            session.add_measurement('bad', 'S1', 'R1', equipment=('mic 9',))
        with self.assertRaises(KeyError):
            session.set_result('nothing', 'T30', 1.)

    def test_table_and_summary(self):
        session = small()
        self.assertEqual(session.distance('S1-R1'), 5.)
        self.assertEqual(session.table(), [
            {'measurement': 'S1-R1', 'source': 'S1', 'receiver': 'R1',
             'distance': 5., 'T30': 1.42}])
        text = session.summary()
        self.assertIn('1 instruments, 2 positions, 1 measurements', text)
        self.assertIn('S1-R1: S1 -> R1 5.00 m; T30 = 1.42', text)

    def test_batch_over_audio_files(self):
        with tempfile.TemporaryDirectory() as folder:
            time = np.arange(8000) / 8000.
            # A full-scale sine, one at half of it, and a broken file.
            for name, amplitude in (('a.wav', 1.), ('b.wav', 0.5)):
                wavfile.write(os.path.join(folder, name), 8000,
                              (amplitude * 32767
                               * np.sin(2 * np.pi * 440 * time)
                               ).astype(np.int16))
            with open(os.path.join(folder, 'c.wav'), 'w') as file:
                file.write('not audio')
            table = os.path.join(folder, 'out.csv')
            rows = sessions.batch(os.path.join(folder, '*.wav'), table)
            self.assertEqual([row['file'] for row in rows],
                             ['a.wav', 'b.wav', 'c.wav'])
            self.assertAlmostEqual(rows[0]['level_dBFS'], 0., delta=0.01)
            self.assertAlmostEqual(rows[1]['level_dBFS'], -6.02, delta=0.01)
            self.assertAlmostEqual(rows[1]['peak_dBFS'], -6.02, delta=0.01)
            self.assertAlmostEqual(rows[0]['crest_dB'], 3.01, delta=0.01)
            self.assertEqual(rows[0]['duration_s'], 1.)
            self.assertIn('error', rows[2])
            with open(table) as file:
                lines = file.read().splitlines()
            self.assertEqual(
                lines[0], 'file,duration_s,level_dBFS,peak_dBFS,crest_dB,'
                'error')
            self.assertEqual(len(lines), 4)
            # A metric of the user.
            mine = sessions.batch(os.path.join(folder, 'a.wav'),
                                  metrics={'samples': lambda x, fs: x.size})
            self.assertEqual(mine[0]['samples'], 8000.)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            small().save(folder)
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(sessions.main(['info', folder]), 0)
                self.assertEqual(sessions.main(['nothing']), 2)
            self.assertIn('Room 12', output.getvalue())

    def test_panel_shows_a_session(self):
        panel = sessions.SessionPanel(show=False)
        self.assertEqual(len(panel.rows), 12)
        panel.set(source='S2', result='T30')
        self.assertEqual(len(panel.rows), 6)
        self.assertTrue(all(row['source'] == 'S2' for row in panel.rows))


if __name__ == '__main__':
    unittest.main()
