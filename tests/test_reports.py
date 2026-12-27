"""
Tests for pytta.reports with the requirements of ISO 16283-1:2014,
Clauses 12 and 14. Each test pins one rule.
"""
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from pytta import reports

BANDS = np.array([100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000,
                  1250, 1600, 2000, 2500, 3150], dtype=float)
VALUES = np.array([33.24, 36.15, 38.0, 41.36, 44.0, 46.2, 48.9, 50.1, 52.3,
                   53.8, 55.0, 56.4, 57.9, 58.2, 59.95, 60.1])
INFO = {'client': 'A. Client, 1 Example Street',
        'laboratory': 'Acoustics Lab',
        'date': '2026-12-27',
        'construction': 'Party wall between flats 12 and 13, masonry',
        'sourceVolume': 52, 'receivingVolume': 48,
        'procedure': 'Fixed microphones, one loudspeaker in two positions, '
                     'class 1 sound level meter'}


class TestReports(unittest.TestCase):

    def test_graph_has_the_dimensions_of_the_standard(self):
        # 16 bands are 15 steps of 5 mm, and from 30 to 70 dB there are
        # 40 dB at 2 mm each.
        import matplotlib.pyplot as plt
        figure, ax = reports.insulation_graph(BANDS, VALUES)
        box = ax.get_position()
        width, height = figure.get_size_inches() * 25.4
        self.assertAlmostEqual(box.width * width, 75., places=6)
        self.assertAlmostEqual(box.height * height, 80., places=6)
        self.assertEqual(ax.get_ylim(), (30., 70.))
        plt.close(figure)
        with self.assertRaises(ValueError):
            reports.insulation_graph(BANDS[::2], VALUES[::2])

    def test_report_is_refused_while_an_item_is_missing(self):
        incomplete = dict(INFO, date='')
        del incomplete['client']
        with self.assertRaises(ValueError) as error:
            reports.insulation_report('unused.pdf', BANDS, VALUES,
                                      incomplete)
        self.assertIn("'client'", str(error.exception))
        self.assertIn("'date'", str(error.exception))
        with self.assertRaises(ValueError):
            reports.insulation_report('unused.pdf', BANDS, VALUES, INFO,
                                      quantity='R')

    def test_html_report_has_the_items_and_the_values(self):
        # One decimal place, "≥" for the bands at the limit, and the
        # statement that the rating comes from a field method.
        atLimit = np.zeros(16, dtype=bool)
        atLimit[-1] = True
        with tempfile.TemporaryDirectory() as folder:
            path = reports.insulation_report(
                os.path.join(folder, 'report.html'), BANDS, VALUES, INFO,
                atLimit=atLimit, singleNumber='DnT,w (C; Ctr) = 52 (-1; -5)'
                ' dB')
            with open(path, encoding='utf-8') as file:
                page = file.read()
        for text in ('ISO 16283-1:2014', 'A. Client', 'Acoustics Lab',
                     '2026-12-27', 'Party wall', '52 m3', '48 m3',
                     'field method', '<td>33.2</td>', '<td>36.2</td>',
                     '<td>60.0</td>', '<td>≥ 60.1</td>', 'image/svg+xml'):
            self.assertIn(text, page)

    def test_pdf_report_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = reports.insulation_report(
                os.path.join(folder, 'report.pdf'), BANDS, VALUES,
                dict(INFO, area=10.5), quantity='R')
            with open(path, 'rb') as file:
                self.assertEqual(file.read(5), b'%PDF-')
            self.assertGreater(os.path.getsize(path), 5000)
            with self.assertRaises(ValueError):
                reports.insulation_report(os.path.join(folder, 'r.docx'),
                                          BANDS, VALUES, INFO)


if __name__ == '__main__':
    unittest.main()
