"""
Tests for pytta.edu.labs, the answer key and the marking of the
laboratory scripts. Each test pins one rule.
"""
import glob
import json
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import pytta
from pytta.edu import labs
from pytta.edu import check as checker

LABS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..',
                                     'examples', 'edu', '*.ipynb')))


def notebook(*cells):
    return {'cells': [{'cell_type': 'code', 'source': [cell],
                       'metadata': {}, 'outputs': [],
                       'execution_count': None} for cell in cells],
            'metadata': {}, 'nbformat': 4, 'nbformat_minor': 5}


HEAD = 'from pytta.edu.check import check\n'
SCRIPT = notebook(HEAD,
                  "area = ...   # m2\ncheck('A', area, 3. * 4.)",
                  "ratio = ...\ncheck('B', ratio, 10. / 4., hint='10 / 4')")


def handed_in(first, second):
    return notebook(HEAD, first, second)


class TestTeacher(unittest.TestCase):

    def tearDown(self):
        pytta.edu.set_language('en')
        checker.reset()

    def test_answer_key_fills_each_blank_with_what_is_checked(self):
        key = labs.solve(SCRIPT)
        self.assertEqual(''.join(key['cells'][1]['source']),
                         "area = 3. * 4.   # m2\ncheck('A', area, 3. * 4.)")
        # The script given is not changed.
        self.assertIn('...', ''.join(SCRIPT['cells'][1]['source']))
        result = labs.run(key)
        self.assertTrue(all(entry['correct']
                            for entry in result['answers'].values()))

    def test_answer_key_of_every_script_is_all_correct(self):
        self.assertEqual(len(LABS), 6)
        for path in LABS:
            with tempfile.TemporaryDirectory() as folder:
                output = os.path.join(folder, 'key.ipynb')
                labs.solve(path, output)
                with open(output, encoding='utf-8') as file:
                    self.assertNotIn('= ...', file.read())
                result = labs.run(output)
            name = os.path.basename(path)
            self.assertEqual(result['errors'], [], name)
            self.assertGreaterEqual(len(result['answers']), 6, name)
            for exercise, entry in result['answers'].items():
                self.assertTrue(entry['correct'], name + ' ' + exercise)

    def test_marks_use_the_expected_values_of_the_teacher(self):
        with tempfile.TemporaryDirectory() as folder:
            files = {
                # Both right.
                'ana.ipynb': handed_in(
                    "area = 12.\ncheck('A', area, 3. * 4.)",
                    "ratio = 2.5\ncheck('B', ratio, 10. / 4.)"),
                # One wrong, and one made right by changing the cell.
                'bia.ipynb': handed_in(
                    "area = 14.\ncheck('A', area, 3. * 4.)",
                    "ratio = 7.\ncheck('B', ratio, 7.)"),
                # A broken cell, a blank, and a missing exercise.
                'caio.ipynb': handed_in(
                    "area = 1 / 0\ncheck('A', area, 3. * 4.)",
                    "ratio = ..."),
            }
            for name, content in files.items():
                with open(os.path.join(folder, name), 'w') as file:
                    json.dump(content, file)
            rows = labs.grade(folder, SCRIPT)
            self.assertEqual([row['file'] for row in rows],
                             ['ana.ipynb', 'bia.ipynb', 'caio.ipynb'])
            self.assertEqual([row['correct'] for row in rows], [2, 0, 0])
            self.assertEqual([row['total'] for row in rows], [2, 2, 2])
            self.assertEqual([row['errors'] for row in rows], [0, 0, 1])
            self.assertFalse(rows[1]['B'])
            table = os.path.join(folder, 'marks.csv')
            labs.write_csv(rows, table)
            with open(table) as file:
                lines = file.read().splitlines()
            self.assertEqual(lines[0], 'file,correct,total,errors,A,B')
            self.assertEqual(lines[1], 'ana.ipynb,2,2,0,1,1')

    def test_running_a_notebook_leaves_the_session_as_it_was(self):
        checker.reset()
        checker.check('mine', 1., 1., quiet=True)
        labs.run(labs.solve(SCRIPT))
        self.assertEqual([entry['name'] for entry in checker.history],
                         ['mine'])

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            script = os.path.join(folder, 'script.ipynb')
            with open(script, 'w') as file:
                json.dump(SCRIPT, file)
            key = os.path.join(folder, 'key.ipynb')
            self.assertEqual(labs.main(['solve', script, key]), 0)
            self.assertTrue(os.path.exists(key))
            self.assertEqual(labs.main(['nothing']), 2)


if __name__ == '__main__':
    unittest.main()
