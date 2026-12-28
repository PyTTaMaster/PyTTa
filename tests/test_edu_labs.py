"""
Tests for pytta.edu.check and for the laboratory notebooks of
examples/edu. Each test pins one rule.
"""
import glob
import json
import os
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

import pytta
from pytta.edu import check as checker

LABS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..',
                                     'examples', 'edu', '*.ipynb')))


class TestCheck(unittest.TestCase):

    def setUp(self):
        checker.reset()

    def tearDown(self):
        pytta.edu.set_language('en')
        checker.reset()

    def test_answer_within_the_tolerance_is_correct(self):
        # 2 % by default: 0.69 against 0.68 is right, 0.70 is too high and
        # 0.66 too low. With no answer yet nothing is judged.
        self.assertTrue(checker.check('T', 0.69, 0.68, quiet=True))
        self.assertFalse(checker.check('T', 0.70, 0.68, quiet=True))
        self.assertFalse(checker.check('T', 0.66, 0.68, quiet=True))
        self.assertFalse(checker.check('T', ..., 0.68, quiet=True))
        self.assertFalse(checker.check('T', None, 0.68, quiet=True))

    def test_message_points_the_way_without_the_value(self):
        import contextlib
        import io
        pytta.edu.set_language('pt')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            checker.check('Exercício 1', 1.2, 0.6827, hint='T = 0,161 V / A')
            checker.check('Exercício 1', 0.683, 0.6827, unit='s')
        text = out.getvalue()
        self.assertIn('alta demais', text)
        self.assertIn('Dica: T = 0,161 V / A', text)
        self.assertIn('correto', text)
        # The expected value is shown only once the answer is right.
        self.assertNotIn('0.6827', text.split('\n')[0])

    def test_arrays_and_exact_answers(self):
        self.assertTrue(checker.check('bands', [1.0, 2.01], [1.0, 2.0],
                                      quiet=True))
        self.assertFalse(checker.check('bands', [1.0], [1.0, 2.0],
                                       quiet=True))
        self.assertTrue(checker.check('bits', 15, 15, tolerance=0.,
                                      quiet=True))
        self.assertFalse(checker.check('bits', 14, 15, tolerance=0.,
                                       quiet=True))

    def test_summary_counts_the_last_answer_of_each_question(self):
        checker.check('a', 1.5, 1., quiet=True)
        checker.check('a', 1., 1., quiet=True)
        checker.check('b', 3., 1., quiet=True)
        self.assertEqual(checker.summary(quiet=True), (1, 2))


class TestLabs(unittest.TestCase):

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        pytta.edu.set_language('en')
        checker.reset()

    def test_there_is_a_script_for_each_subject(self):
        self.assertEqual(len(LABS), 6)

    def test_every_script_runs_and_checks_its_exercises(self):
        # As handed to the student, with the answers left blank, every
        # cell runs, each exercise is checked against a finite value, and
        # none counts as correct. Each script has at least six exercises.
        for path in LABS:
            checker.reset()
            with open(path, encoding='utf-8') as file:
                notebook = json.load(file)
            namespace = {}
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    exec(''.join(cell['source']), namespace)
            name = os.path.basename(path)
            self.assertGreaterEqual(len(checker.history), 6, name)
            for entry in checker.history:
                self.assertTrue(np.all(np.isfinite(entry['expected'])), name)
                self.assertFalse(entry['correct'], name)
            # With the expected value as the answer, each one is correct.
            for entry in list(checker.history):
                self.assertTrue(checker.check(entry['name'],
                                              entry['expected'],
                                              entry['expected'],
                                              quiet=True), name)


    def test_english_scripts_ask_the_same_as_the_portuguese_ones(self):
        # One English script for each Portuguese one, with the same
        # exercises in the same order: equal expected values and
        # tolerances, and none right while the answers are blank.
        from pytta.edu import labs
        english = sorted(glob.glob(os.path.join(os.path.dirname(LABS[0]),
                                                'en', '*.ipynb')))
        self.assertEqual(len(english), len(LABS))
        for here, there in zip(LABS, english):
            ours = list(labs.run(here)['answers'].values())
            theirs = labs.run(there)
            self.assertEqual(theirs['errors'], [], there)
            theirs = list(theirs['answers'].values())
            self.assertEqual(len(ours), len(theirs), there)
            for one, other in zip(ours, theirs):
                self.assertEqual(other['name'],
                                 one['name'].replace('Exercício',
                                                     'Exercise'))
                np.testing.assert_allclose(other['expected'],
                                           one['expected'])
                self.assertEqual(other['tolerance'], one['tolerance'])
                self.assertFalse(other['correct'])


if __name__ == '__main__':
    unittest.main()
