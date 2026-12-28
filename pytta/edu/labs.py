# -*- coding: utf-8 -*-
"""
Tools for whoever teaches with the laboratory scripts of pytta.edu: the
answer key of a script, and the marking of the scripts handed in.

A laboratory script is a notebook in which the student replaces each
`...` with a calculation and gives the result to
`pytta.edu.check.check`. From such a notebook:

    * `solve` writes the answer key, the same notebook with each `...`
      replaced by the expression that the script checks against;
    * `run` executes a notebook, without Jupyter, and returns what each
      exercise was given and whether it was right;
    * `grade` runs the notebooks of a class and compares the answers
      with the expected values of the script as the teacher has it, not
      with those written in the file of the student, so that changing
      the expected value in a cell does not make an answer right;
    * `write_csv` saves the marks as a table.

Running a notebook runs its code. `run` and `grade` execute whatever the
student wrote, with the permissions of whoever calls them, so notebooks
from people one does not know should be marked in a sandbox.

From the command line:

    python -m pytta.edu.labs solve script.ipynb key.ipynb
    python -m pytta.edu.labs grade script.ipynb folder marks.csv

Available functions:

    >>> pytta.edu.labs.solve(notebook, output)
    >>> pytta.edu.labs.run(notebook)
    >>> pytta.edu.labs.grade(submissions, reference)
    >>> pytta.edu.labs.write_csv(rows, fileName)
"""

import ast
import contextlib
import copy
import csv
import glob
import io
import json
import os
import sys

import numpy as np

from . import check as _check


__all__ = ['solve', 'run', 'grade', 'write_csv']


def _load(notebook):
    if isinstance(notebook, dict):
        return notebook
    with open(notebook, encoding='utf-8') as file:
        return json.load(file)


def _source(cell):
    source = cell['source']
    return source if isinstance(source, str) else ''.join(source)


def _solve_cell(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    blanks, calls = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.Constant) \
                and node.value.value is Ellipsis:
            blanks[node.targets[0].id] = node
        elif isinstance(node, ast.Call) \
                and getattr(node.func, 'id', getattr(node.func, 'attr',
                                                     None)) == 'check' \
                and len(node.args) >= 3 \
                and isinstance(node.args[1], ast.Name):
            calls[node.args[1].id] = node
    lines = source.split('\n')
    before = {}
    for name, blank in blanks.items():
        if name not in calls:
            continue
        call = calls[name]
        answer = ' '.join(ast.get_source_segment(source,
                                                 call.args[2]).split())
        row = blank.value.lineno - 1
        solved = lines[row][:blank.value.col_offset] + answer \
            + lines[row][blank.value.end_col_offset:]
        # The answer goes right before its check, after whatever the
        # script computes in between and the answer may need.
        lines[row] = None
        before.setdefault(call.lineno - 1, []).append(solved)
    result = []
    for row, line in enumerate(lines):
        result.extend(before.get(row, []))
        if line is not None:
            result.append(line)
    return '\n'.join(result)


def solve(notebook, output=None):
    """
    Answer key of a laboratory script.

    Each `name = ...` whose name is then given to `check` gets the
    expression that `check` compares it with.

    Parameters (default), (type):
    ------------------------------

        * notebook (), (str | dict):
            file name of the script, or the notebook already loaded;

        * output (None), (str):
            file name for the answer key. None does not write a file;

    Return (type):
    --------------

        * key (dict):
            the solved notebook. The one given is not changed.
    """
    key = copy.deepcopy(_load(notebook))
    for cell in key['cells']:
        if cell['cell_type'] == 'code':
            solved = _solve_cell(_source(cell))
            cell['source'] = solved.splitlines(keepends=True)
    if output is not None:
        with open(output, 'w', encoding='utf-8') as file:
            json.dump(key, file, ensure_ascii=False, indent=1)
            file.write('\n')
    return key


def run(notebook):
    """
    Execute the code cells of a notebook, in order, without Jupyter, and
    collect what its exercises were given.

    A cell that raises does not stop the run: the error is counted and
    the next cell is executed, as happens when a student leaves a
    broken cell behind.

    Parameters (default), (type):
    ------------------------------

        * notebook (), (str | dict):
            file name of the notebook, or the notebook already loaded;

    Return (type):
    --------------

        * result (dict):

            - 'answers': for each exercise, by name, the last 'answer'
              given, the 'expected' value and 'tolerance' written in
              the notebook, and whether it was 'correct';
            - 'errors': the messages of the cells that raised.
    """
    import matplotlib.pyplot as plt
    saved = list(_check.history)
    _check.reset()
    namespace, errors = {'__name__': '__lab__'}, []
    try:
        for cell in _load(notebook)['cells']:
            if cell['cell_type'] != 'code':
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(_source(cell), namespace)
            except Exception as error:
                errors.append('%s: %s' % (type(error).__name__, error))
        answers = {entry['name']: dict(entry) for entry in _check.history}
    finally:
        _check.history[:] = saved
        plt.close('all')
    return {'answers': answers, 'errors': errors}


def _right(answer, expected, tolerance):
    if answer is None or answer is Ellipsis:
        return False
    try:
        answer = np.asarray(answer, dtype=float)
    except (TypeError, ValueError):
        return False
    expected = np.asarray(expected, dtype=float)
    if answer.shape != expected.shape:
        return False
    allowed = np.where(expected != 0, tolerance * np.abs(expected),
                       tolerance)
    return bool(np.all(np.abs(answer - expected) <= allowed))


def grade(submissions, reference):
    """
    Mark the notebooks handed in by a class.

    Parameters (default), (type):
    ------------------------------

        * submissions (), (str | list):
            a folder with the notebooks, or a list of file names;

        * reference (), (str | dict):
            the script as the teacher has it. Its expected values and
            tolerances are the ones that count;

    Return (type):
    --------------

        * rows (list of dict):
            one for each notebook, in the order of the file names, with
            'file', 'correct' (number of right answers), 'total'
            (number of exercises of the script), 'errors' (cells that
            raised), and one entry for each exercise, by name, True or
            False. An exercise that the notebook does not have counts
            as wrong.
    """
    if isinstance(submissions, str):
        submissions = sorted(glob.glob(os.path.join(submissions,
                                                    '*.ipynb')))
    key = run(solve(reference))['answers']
    rows = []
    for path in submissions:
        try:
            result = run(path)
        except (OSError, ValueError, KeyError) as error:
            result = {'answers': {}, 'errors': ['%s: %s' % (
                type(error).__name__, error)]}
        row = {'file': os.path.basename(path)}
        marks = {}
        for name, entry in key.items():
            given = result['answers'].get(name, {}).get('answer')
            marks[name] = _right(given, entry['expected'],
                                 entry['tolerance'])
        row['correct'] = sum(marks.values())
        row['total'] = len(marks)
        row['errors'] = len(result['errors'])
        row.update(marks)
        rows.append(row)
    return rows


def write_csv(rows, fileName):
    """
    Save the marks of `grade` as a table, one line for each notebook,
    with 1 and 0 for the exercises.
    """
    if not rows:
        raise ValueError("There are no rows to write.")
    with open(fileName, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: int(value) if isinstance(value, bool)
                             else value for key, value in row.items()})


def main(arguments=None):
    """Entry point of `python -m pytta.edu.labs`."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) == 3 and arguments[0] == 'solve':
        solve(arguments[1], arguments[2])
        print('Answer key written to %s' % arguments[2])
    elif len(arguments) == 4 and arguments[0] == 'grade':
        rows = grade(arguments[2], arguments[1])
        write_csv(rows, arguments[3])
        for row in rows:
            print('%-40s %d / %d' % (row['file'], row['correct'],
                                     row['total']))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
