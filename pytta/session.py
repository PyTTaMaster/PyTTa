# -*- coding: utf-8 -*-
"""
A measurement session as one project: what was used, where, and what
was measured, kept together and readable years later.

A measurement campaign is more than its signals. Which microphone was
on which channel, with which sensitivity; where the source and the
receivers stood; the temperature of the day; which file belongs to
which pair of positions. `Session` keeps all of that:

    >>> session = pytta.session.Session('Auditorium, March')
    >>> session.add_equipment('mic 1', kind='microphone', serial='1234',
    ...                       sensitivity=0.0481)
    >>> session.add_position('S1', 'source', (2., 3., 1.5))
    >>> session.add_position('R1', 'receiver', (8., 4., 1.2))
    >>> session.add_measurement('S1-R1', source='S1', receiver='R1',
    ...                         data=ir, samplingRate=48000,
    ...                         conditions={'temperature': 22.})
    >>> session.set_result('S1-R1', 'T30', 1.42)
    >>> session.save('auditorium')

`save` writes a folder with one text file, `session.json`, that any
program and any person can read, and the signals next to it as NumPy
files. `Session.load` reads it back. Nothing is in a format of PyTTa
alone, which is the point: the record should outlive the software.

`batch` applies one analysis to many audio files and writes a table,
and `python -m pytta.session` does both from the shell:

    python -m pytta.session info auditorium
    python -m pytta.session batch results.csv *.wav

Available:

    >>> pytta.session.Session(name)
    >>> pytta.session.Session.load(folder)
    >>> pytta.session.METRICS
    >>> pytta.session.batch(files, output)
    >>> pytta.session.SessionPanel()
"""

import csv
import datetime
import glob
import json
import os
import sys

import numpy as np

from .edu._demo import Demo


__all__ = ['Session', 'METRICS', 'batch', 'SessionPanel']


class Session(object):
    """
    A measurement session.

    Parameters (default), (type):
    ------------------------------

        * name (), (str):
            name of the session;

        * notes (''), (str):
            free text: place, people, purpose.

    Attributes:
    -----------

        * equipment, positions, measurements: dicts, by name, in the
          order in which they were added;
        * created: date and time of creation, as text.
    """

    def __init__(self, name, notes=''):
        self.name, self.notes = name, notes
        self.created = datetime.datetime.now().isoformat(timespec='seconds')
        self.equipment, self.positions, self.measurements = {}, {}, {}
        self._data = {}

    @staticmethod
    def _new(table, name, what):
        if name in table:
            raise ValueError("There is already %s called '%s'."
                             % (what, name))

    def add_equipment(self, name, kind='', serial='', sensitivity=None,
                      unit='', calibrated='', **more):
        """
        Add an instrument.

        Parameters (default), (type):
        ------------------------------

            * name (), (str):
                how it is called in the session;

            * kind (''), (str):
                'microphone', 'accelerometer', 'sound card', ...;

            * serial (''), (str):
                serial number;

            * sensitivity (None), (float), unit (''), (str):
                sensitivity and its unit, e.g. 0.0481 and 'V/Pa';

            * calibrated (''), (str):
                date of the last calibration;

            * more:
                any other fact worth keeping, as text or numbers.
        """
        self._new(self.equipment, name, 'an instrument')
        self.equipment[name] = dict(kind=kind, serial=serial,
                                    sensitivity=sensitivity, unit=unit,
                                    calibrated=calibrated, **more)

    def add_position(self, name, kind, coordinates, **more):
        """
        Add a position of a source or of a receiver.

        Parameters (default), (type):
        ------------------------------

            * name (), (str):
                e.g. 'S1' or 'R3';

            * kind (), (str):
                'source' or 'receiver';

            * coordinates (), (tuple):
                x, y and z, in metres.
        """
        self._new(self.positions, name, 'a position')
        if kind not in ('source', 'receiver'):
            raise ValueError("'kind' is 'source' or 'receiver'.")
        self.positions[name] = dict(kind=kind,
                                    coordinates=[float(value) for value
                                                 in coordinates], **more)

    def add_measurement(self, name, source=None, receiver=None, data=None,
                        samplingRate=None, equipment=(), conditions=None,
                        notes=''):
        """
        Add a measurement.

        Parameters (default), (type):
        ------------------------------

            * name (), (str):
                name of the measurement;

            * source (None), (str), receiver (None), (str):
                names of its positions, which have to be in the
                session;

            * data (None), (array-like):
                its signal, e.g. an impulse response, saved next to the
                session;

            * samplingRate (None), (int):
                sampling rate of the signal, in Hz;

            * equipment (()), (list):
                names of the instruments used, which have to be in the
                session;

            * conditions (None), (dict):
                e.g. {'temperature': 22., 'humidity': 55.};

            * notes (''), (str):
                free text.
        """
        self._new(self.measurements, name, 'a measurement')
        for position, kind in ((source, 'source'), (receiver, 'receiver')):
            if position is not None and (
                    position not in self.positions
                    or self.positions[position]['kind'] != kind):
                raise ValueError("'%s' is not a %s of the session."
                                 % (position, kind))
        for instrument in equipment:
            if instrument not in self.equipment:
                raise ValueError("'%s' is not an instrument of the session."
                                 % instrument)
        self.measurements[name] = dict(
            source=source, receiver=receiver, samplingRate=samplingRate,
            equipment=list(equipment), conditions=dict(conditions or {}),
            notes=notes, results={},
            time=datetime.datetime.now().isoformat(timespec='seconds'))
        if data is not None:
            self._data[name] = np.asarray(data)

    def data(self, name):
        """The signal of a measurement, or None when it has none."""
        if name not in self.measurements:
            raise KeyError("No measurement is called '%s'." % name)
        return self._data.get(name)

    def set_result(self, measurement, quantity, value):
        """Keep a result of a measurement, a number or a list of
        numbers, e.g. set_result('S1-R1', 'T30', 1.42)."""
        if measurement not in self.measurements:
            raise KeyError("No measurement is called '%s'." % measurement)
        self.measurements[measurement]['results'][quantity] = \
            np.asarray(value, dtype=float).tolist()

    def distance(self, measurement):
        """Distance from the source to the receiver of a measurement,
        in metres, or None when it does not have both."""
        entry = self.measurements[measurement]
        if entry['source'] is None or entry['receiver'] is None:
            return None
        return float(np.linalg.norm(np.subtract(
            self.positions[entry['source']]['coordinates'],
            self.positions[entry['receiver']]['coordinates'])))

    def table(self):
        """
        The measurements as rows: one dict for each, with its name,
        positions, distance, and one entry for each result that is a
        single number.
        """
        rows = []
        for name, entry in self.measurements.items():
            row = {'measurement': name, 'source': entry['source'],
                   'receiver': entry['receiver'],
                   'distance': self.distance(name)}
            for quantity, value in entry['results'].items():
                if np.ndim(value) == 0:
                    row[quantity] = value
            rows.append(row)
        return rows

    def summary(self):
        """The session as a short text."""
        lines = ['%s (%s)' % (self.name, self.created)]
        if self.notes:
            lines.append(self.notes)
        lines.append('%d instruments, %d positions, %d measurements'
                     % (len(self.equipment), len(self.positions),
                        len(self.measurements)))
        for row in self.table():
            results = ', '.join('%s = %.3g' % (key, value)
                                for key, value in row.items()
                                if key not in ('measurement', 'source',
                                               'receiver', 'distance'))
            distance = '' if row['distance'] is None \
                else ' %.2f m' % row['distance']
            lines.append('  %s: %s -> %s%s%s' % (
                row['measurement'], row['source'], row['receiver'],
                distance, '; ' + results if results else ''))
        return '\n'.join(lines)

    def save(self, folder):
        """
        Write the session to a folder: `session.json`, and one `.npy`
        file for the signal of each measurement that has one.
        """
        os.makedirs(folder, exist_ok=True)
        measurements = {}
        for index, (name, entry) in enumerate(self.measurements.items()):
            entry = dict(entry)
            if name in self._data:
                entry['file'] = 'measurement_%03d.npy' % index
                np.save(os.path.join(folder, entry['file']),
                        self._data[name])
            measurements[name] = entry
        content = {'format': 'pytta.session', 'version': 1,
                   'name': self.name, 'notes': self.notes,
                   'created': self.created, 'equipment': self.equipment,
                   'positions': self.positions,
                   'measurements': measurements}
        with open(os.path.join(folder, 'session.json'), 'w',
                  encoding='utf-8') as file:
            json.dump(content, file, ensure_ascii=False, indent=2)
        return folder

    @classmethod
    def load(cls, folder):
        """Read a session from a folder written by `save`."""
        with open(os.path.join(folder, 'session.json'),
                  encoding='utf-8') as file:
            content = json.load(file)
        if content.get('format') != 'pytta.session':
            raise ValueError("'%s' does not hold a session." % folder)
        session = cls(content['name'], content.get('notes', ''))
        session.created = content['created']
        session.equipment = content['equipment']
        session.positions = content['positions']
        for name, entry in content['measurements'].items():
            fileName = entry.pop('file', None)
            session.measurements[name] = entry
            if fileName is not None:
                session._data[name] = np.load(os.path.join(folder, fileName))
        return session


def _samples(data):
    data = np.asarray(data)
    if data.dtype.kind in 'iu':
        data = data / float(np.iinfo(data.dtype).max)
    data = data.astype(float)
    return data[:, 0] if data.ndim > 1 else data


def _level(x):
    return 10 * np.log10(np.mean(x**2)) if x.size and np.any(x) \
        else float('-inf')


#: What `batch` computes for each file: name and function of the
#: samples (first channel, full scale 1) and the sampling rate.
METRICS = {
    'duration_s': lambda x, fs: x.size / fs,
    'level_dBFS': lambda x, fs: _level(x) + 3.0103,
    'peak_dBFS': lambda x, fs: 20 * np.log10(np.max(np.abs(x)))
    if np.any(x) else float('-inf'),
    'crest_dB': lambda x, fs: 20 * np.log10(np.max(np.abs(x))) - _level(x)
    if np.any(x) else float('nan'),
}


def batch(files, output=None, metrics=None):
    """
    Apply the same analysis to many audio files.

    Parameters (default), (type):
    ------------------------------

        * files (), (str | list):
            WAV files: a list of names, or a pattern such as
            'takes/*.wav';

        * output (None), (str):
            name of a CSV file for the table. None writes none;

        * metrics (None), (dict):
            what to compute: name and function of the samples of the
            first channel, with full scale at 1, and of the sampling
            rate. None takes `METRICS`: duration, rms level relative to
            a full-scale sine, peak and crest factor;

    Return (type):
    --------------

        * rows (list of dict):
            one for each file, in the order of the names, with 'file'
            and one entry for each metric. A file that cannot be read
            has 'error' and no metrics.
    """
    from scipy.io import wavfile
    if isinstance(files, str):
        files = sorted(glob.glob(files))
    metrics = METRICS if metrics is None else metrics
    rows = []
    for path in files:
        row = {'file': os.path.basename(path)}
        try:
            samplingRate, data = wavfile.read(path)
            samples = _samples(data)
            for name, function in metrics.items():
                row[name] = float(function(samples, samplingRate))
        except Exception as error:
            row['error'] = '%s: %s' % (type(error).__name__, error)
        rows.append(row)
    if output is not None:
        fields = ['file'] + list(metrics) + ['error']
        with open(output, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=fields, restval='')
            writer.writeheader()
            writer.writerows(rows)
    return rows


def _example():
    # A small session for the panel: a hall with two sources and six
    # receivers, and a level that falls with the distance.
    session = Session('Example hall', 'Simulated values, to show the '
                      'window.')
    session.add_equipment('omni source', kind='loudspeaker')
    session.add_equipment('mic 1', kind='microphone', sensitivity=0.05,
                          unit='V/Pa')
    session.add_position('S1', 'source', (3., 5., 1.5))
    session.add_position('S2', 'source', (3., 9., 1.5))
    rng = np.random.default_rng(0)
    for index in range(6):
        session.add_position('R%d' % (index + 1), 'receiver',
                             (7. + 3. * (index // 2), 4. + 6. * (index % 2),
                              1.2))
    for source in ('S1', 'S2'):
        for index in range(6):
            receiver = 'R%d' % (index + 1)
            name = '%s-%s' % (source, receiver)
            session.add_measurement(name, source, receiver,
                                    equipment=('omni source', 'mic 1'),
                                    conditions={'temperature': 22.})
            distance = session.distance(name)
            session.set_result(name, 'T30', 1.4 + 0.05
                               * rng.standard_normal())
            session.set_result(name, 'G', 12. - 1.5 * np.log2(distance)
                               + 0.3 * rng.standard_normal())
    return session


class SessionPanel(Demo):
    """
    A session seen from above: the positions of the sources and of the
    receivers, with the pairs that were measured, coloured by one of
    their results; and that result against the distance. It opens with
    an example, and shows any session given as `SessionPanel.session`
    before the first drawing, or with `show_session`.
    """

    title = 'Measurement session'
    figureSize = (10.5, 6.5)
    choices = (('result', 'Result', ('G', 'T30')),
               ('source', 'Source', ('all', 'S1', 'S2')))
    session = None

    def build(self, area):
        if self.session is None:
            self.session = _example()
        grid = area.subgridspec(1, 2, wspace=0.3)
        self.planAxes = self.figure.add_subplot(grid[0])
        self.valueAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        session, quantity = self.session, self.values['result']
        rows = [row for row in session.table()
                if quantity in row and self.values['source']
                in ('all', row['source'])]
        self.rows = rows
        values = np.array([row[quantity] for row in rows])
        axes = self.planAxes
        axes.clear()
        colours = None
        for row, value in zip(rows, values):
            start = session.positions[row['source']]['coordinates']
            end = session.positions[row['receiver']]['coordinates']
            axes.plot([start[0], end[0]], [start[1], end[1]], color='0.6',
                      linewidth=0.5)
        if rows:
            ends = np.array([session.positions[row['receiver']]
                             ['coordinates'] for row in rows])
            colours = axes.scatter(ends[:, 0], ends[:, 1], c=values, s=90,
                                   cmap='viridis', zorder=3)
        for name, position in session.positions.items():
            x, y = position['coordinates'][:2]
            if position['kind'] == 'source':
                axes.plot(x, y, '*', color='C3', markersize=14, zorder=4)
            axes.annotate(name, (x, y), textcoords='offset points',
                          xytext=(6, 6), fontsize=8)
        axes.set_aspect('equal')
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
        axes.set_title(session.name, fontsize=9)
        axes = self.valueAxes
        axes.clear()
        if rows:
            axes.scatter([row['distance'] for row in rows], values,
                         c=values, cmap='viridis', s=40)
        axes.set_xlabel('Distance from the source [m]')
        axes.set_ylabel(quantity)


def main(arguments=None):
    """Entry point of `python -m pytta.session`."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) == 2 and arguments[0] == 'info':
        print(Session.load(arguments[1]).summary())
        return 0
    if len(arguments) >= 3 and arguments[0] == 'batch':
        rows = batch(arguments[2:], arguments[1])
        for row in rows:
            print(row['file'], row.get('error', '%.1f dBFS'
                                       % row.get('level_dBFS', float('nan'))))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
