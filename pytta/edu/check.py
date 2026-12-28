# -*- coding: utf-8 -*-
"""
Automatic checking of the answers of a laboratory script.

In a notebook the student computes a value and gives it to `check`, which
says whether it is right within a tolerance. When it is not, it says only
whether the answer is too high or too low, with a hint, and does not show
the expected value, so that the student can try again:

    >>> resposta = ...                       # the student fills this in
    >>> pytta.edu.check.check('Sabine', resposta, 0.68, unit='s',
    ...                       hint='T = 0.161 V / A')

The messages follow `pytta.edu.set_language`. `history` keeps every check
of the session, and `summary()` counts them, for a report at the end of
the script.

Available functions:

    >>> pytta.edu.check.check(name, answer, expected, tolerance)
    >>> pytta.edu.check.summary()
    >>> pytta.edu.check.reset()
"""

import numpy as np

from ._language import get_language


__all__ = ['check', 'summary', 'reset', 'history']

#: Every check of the session: dicts with 'name', 'correct', 'expected',
#: 'answer' and 'tolerance'.
history = []

_TEXT = {
    'en': {'none': '%s: no answer yet.',
           'right': '%s: correct.',
           'high': '%s: not yet, the answer is too high.',
           'low': '%s: not yet, the answer is too low.',
           'shape': '%s: not yet, %d values were expected.',
           'hint': ' Hint: %s',
           'summary': '%d of %d answers correct.'},
    'pt': {'none': '%s: ainda sem resposta.',
           'right': '%s: correto.',
           'high': '%s: ainda não, a resposta está alta demais.',
           'low': '%s: ainda não, a resposta está baixa demais.',
           'shape': '%s: ainda não, eram esperados %d valores.',
           'hint': ' Dica: %s',
           'summary': '%d de %d respostas corretas.'},
}


def check(name, answer, expected, tolerance=0.02, unit='', hint='',
          quiet=False):
    """
    Compare an answer with the expected value and say how it went.

    Parameters (default), (type):
    ------------------------------

        * name (), (str):
            name of the question, for the message;

        * answer (), (float | array-like | None | Ellipsis):
            the answer of the student. None or `...` count as no answer
            yet;

        * expected (), (float | array-like):
            the right value, usually computed by a function of PyTTa in
            the same cell;

        * tolerance (0.02), (float):
            largest difference accepted, as a fraction of the expected
            value, or as an absolute value where that is zero;

        * unit (''), (str):
            unit of the answer, shown with a correct one;

        * hint (''), (str):
            a pointer shown with a wrong answer, e.g. the formula;

        * quiet (False), (bool):
            do not print the message;

    Return (type):
    --------------

        * correct (bool):
            True when every value is within the tolerance.
    """
    text = _TEXT.get(get_language(), _TEXT['en'])
    expected = np.asarray(expected, dtype=float)
    correct = False
    if answer is None or answer is Ellipsis:
        message = text['none'] % name
    else:
        answer = np.asarray(answer, dtype=float)
        if answer.shape != expected.shape:
            message = text['shape'] % (name, expected.size)
        else:
            allowed = np.where(expected != 0,
                               tolerance * np.abs(expected), tolerance)
            difference = answer - expected
            correct = bool(np.all(np.abs(difference) <= allowed))
            if correct:
                shown = ('%.4g' % float(answer) if answer.ndim == 0
                         else ', '.join('%.4g' % v for v in answer.ravel()))
                message = text['right'] % name + ' (%s%s)' % (
                    shown, ' ' + unit if unit else '')
            else:
                worst = difference.ravel()[np.argmax(
                    np.abs(difference / allowed).ravel())]
                message = text['high' if worst > 0 else 'low'] % name
        if not correct and hint:
            message += text['hint'] % hint
    history.append({'name': name, 'correct': correct,
                    'expected': expected, 'answer': answer,
                    'tolerance': tolerance})
    if not quiet:
        print(message)
    return correct


def summary(quiet=False):
    """
    Number of correct answers among the last check of each question.

    Return (type):
    --------------

        * numCorrect (int):
            questions whose last answer was correct;

        * numQuestions (int):
            questions checked in the session.
    """
    last = {}
    for entry in history:
        last[entry['name']] = entry['correct']
    numCorrect, numQuestions = sum(last.values()), len(last)
    if not quiet:
        text = _TEXT.get(get_language(), _TEXT['en'])
        print(text['summary'] % (numCorrect, numQuestions))
    return numCorrect, numQuestions


def reset():
    """Forget the checks of the session."""
    del history[:]
