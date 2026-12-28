# -*- coding: utf-8 -*-
"""
Calculations of the standards shown step by step.

A function of a standard returns a number. A student who is learning the
standard needs what is between the data and that number, to compare with
the calculation made by hand and find where the two part. Each function
here runs a calculation with the functions of PyTTa and returns it as a
list of steps, each with what was done, the clause or formula, and the
value:

    * `field_insulation`: from the levels measured in the two rooms to
      the standardized level difference DnT of ISO 16283-1;
    * `reverberation_time`: the Sabine and Eyring times of a room, with
      the absorption of each surface;
    * `noise_dose`: the daily dose and the normalized exposure level of
      NHO 01;
    * `outdoor_level`: the level at a receiver by ISO 9613-2, term by
      term.

`Steps` can be printed, read as a dict of values, or opened in a window
that shows one step at a time.

Available classes and functions:

    >>> pytta.edu.steps.Steps(title)
    >>> pytta.edu.steps.field_insulation(L1, L2, background, T)
    >>> pytta.edu.steps.reverberation_time(volume, areas, alphas)
    >>> pytta.edu.steps.noise_dose(levels, minutes)
    >>> pytta.edu.steps.outdoor_level(Lw, distance, alpha)
    >>> pytta.edu.steps.StepsViewer(steps)
"""

import numpy as np

from pytta import iso16283, iso9613_2, occupational
from . import roomdesign


__all__ = ['Steps', 'field_insulation', 'reverberation_time', 'noise_dose',
           'outdoor_level', 'StepsViewer']


def _format(value, unit):
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if array.dtype == bool:
        text = ', '.join('yes' if v else 'no' for v in np.atleast_1d(array))
    elif array.ndim == 0:
        text = '%.4g' % float(array)
    else:
        text = ', '.join('%.4g' % v for v in array.ravel())
    return text + (' ' + unit if unit else '')


class Steps(object):
    """
    A calculation as a list of steps.

    Attributes:
    ------------

        * title: what is being calculated;
        * steps: tuples (name, description, value, unit), in order;
        * values: the value of each step by its name;
        * result: the value of the last step.
    """

    def __init__(self, title):
        self.title = title
        self.steps = []

    def add(self, name, description, value, unit=''):
        """Add a step and return its value, so that the calculation can
        go on with it."""
        self.steps.append((name, description, value, unit))
        return value

    @property
    def values(self):
        return {name: value for name, _, value, _ in self.steps}

    @property
    def result(self):
        return self.steps[-1][2]

    def lines(self, count=None):
        """The first `count` steps as lines of text, or all of them."""
        shown = self.steps if count is None else self.steps[:count]
        return ['%d. %s\n   %s = %s' % (n + 1, description, name,
                                        _format(value, unit))
                for n, (name, description, value, unit) in enumerate(shown)]

    def text(self):
        """The whole calculation as text."""
        return '\n'.join([self.title] + self.lines())

    def __str__(self):
        return self.text()

    def __len__(self):
        return len(self.steps)


def field_insulation(L1, L2, background, T, T0=0.5):
    """
    Standardized level difference DnT of ISO 16283-1, step by step, for
    one or more bands.

    Parameters (default), (type):
    ------------------------------

        * L1 (), (array-like):
            levels at the microphone positions of the source room, in
            dB, (positions, bands);

        * L2 (), (array-like):
            levels at the positions of the receiving room, with the
            source on, (positions, bands);

        * background (), (array-like):
            background noise level of the receiving room by band, in dB;

        * T (), (array-like):
            reverberation time of the receiving room by band, in
            seconds;

        * T0 (0.5), (float):
            reference reverberation time, in seconds;

    Return (type):
    --------------

        * steps (Steps):
            the calculation. Its result is DnT by band.
    """
    steps = Steps('Standardized level difference, ISO 16283-1')
    source = steps.add('L1', 'Energy average of the source room, Formula '
                       '(9): 10 lg(mean(10^(Li/10)))',
                       iso16283.energy_average(L1), 'dB')
    receiving = steps.add('Lsb', 'Energy average of the receiving room, '
                          'signal and background together',
                          iso16283.energy_average(L2), 'dB')
    difference = steps.add('Lsb - Lb', 'How far the background noise is '
                           'below it (9.2)',
                           np.round(receiving - np.asarray(background,
                                                           dtype=float), 1),
                           'dB')
    corrected, atLimit = iso16283.background_correction(receiving,
                                                        background)
    steps.add('L2', 'Receiving level corrected for the background: none '
              'from 10 dB, Formula (14) between 6 and 10 dB, 1.3 dB at '
              '6 dB or less', corrected, 'dB')
    steps.add('at the limit', 'Bands where the 1.3 dB correction was used '
              'and the result is a limit of the measurement', atLimit)
    D = steps.add('D', 'Level difference, Formula (1): L1 - L2',
                  source - corrected, 'dB')
    term = steps.add('10 lg(T / T0)', 'Standardization to T0 = %g s' % T0,
                     10 * np.log10(np.asarray(T, dtype=float) / T0), 'dB')
    steps.add('DnT', 'Standardized level difference, Formula (2): '
              'D + 10 lg(T / T0)', D + term, 'dB')
    return steps


def reverberation_time(volume, areas, alphas, names=None):
    """
    Sabine and Eyring reverberation times of a room, step by step, for
    one band.

    Parameters (default), (type):
    ------------------------------

        * volume (), (float):
            volume of the room, in m3;

        * areas (), (array-like):
            area of each surface, in m2;

        * alphas (), (array-like):
            absorption coefficient of each surface in the band;

        * names (None), (list of str):
            name of each surface, for the text;

    Return (type):
    --------------

        * steps (Steps):
            the calculation. Its result is the Eyring time.
    """
    areas = np.asarray(areas, dtype=float)
    alphas = np.asarray(alphas, dtype=float)
    if areas.shape != alphas.shape or areas.ndim != 1:
        raise ValueError("One absorption coefficient is needed for each "
                         "area.")
    names = names or ['surface %d' % (n + 1) for n in range(areas.size)]
    steps = Steps('Reverberation time of a room')
    for name, area, alpha in zip(names, areas, alphas):
        steps.add('A(%s)' % name, 'Absorption of the %s: %g m2 x %g'
                  % (name, area, alpha), area * alpha, 'm2')
    A = steps.add('A', 'Total absorption', float(areas @ alphas), 'm2')
    S = steps.add('S', 'Total surface', float(np.sum(areas)), 'm2')
    mean = steps.add('mean alpha', 'Mean absorption coefficient, A / S',
                     A / S)
    column = [[a] for a in alphas]
    steps.add('T Sabine', 'Sabine: 0.161 V / A',
              float(roomdesign.sabine(volume, areas, column)[0]), 's')
    steps.add('-S ln(1 - mean alpha)', 'Absorption of Eyring',
              -S * np.log(1 - mean), 'm2')
    steps.add('T Eyring', 'Eyring: 0.161 V / (-S ln(1 - mean alpha))',
              float(roomdesign.eyring(volume, areas, column)[0]), 's')
    return steps


def noise_dose(levels, minutes):
    """
    Daily noise dose and normalized exposure level by NHO 01, step by
    step.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            level of each situation of the working day, in dB(A);

        * minutes (), (array-like):
            time spent in each one, in minutes;

    Return (type):
    --------------

        * steps (Steps):
            the calculation. Its result is the judgement of the
            exposure.
    """
    levels = np.atleast_1d(np.asarray(levels, dtype=float))
    minutes = np.atleast_1d(np.asarray(minutes, dtype=float))
    steps = Steps('Occupational exposure to noise, NHO 01')
    for level, time in zip(levels, minutes):
        allowed = occupational.nho01_time(level)
        steps.add('T(%g dB(A))' % level, 'Time allowed at %g dB(A): '
                  '480 / 2^((L - 85) / 3), with L taken to the next whole '
                  'number, and no count below 80 dB(A)' % level, allowed,
                  'min')
        steps.add('C / T at %g dB(A)' % level, 'Fraction of the dose: '
                  '%g min / %.4g min' % (time, allowed),
                  0. if np.isinf(allowed) else time / allowed)
    dose = steps.add('dose', 'Daily dose: 100 x sum of the fractions',
                     occupational.nho01_dose(levels, minutes), '%')
    total = steps.add('TE', 'Duration of the working day',
                      float(np.sum(minutes)), 'min')
    NE = steps.add('NE', 'Exposure level: 10 lg(480 / TE x dose / 100) '
                   '+ 85', occupational.exposure_level(dose, total),
                   'dB(A)')
    NEN = steps.add('NEN', 'Normalized to 8 hours: NE + 10 lg(TE / 480)',
                    occupational.normalized_exposure_level(NE, total),
                    'dB(A)')
    steps.add('judgement', 'Against the action level of 82 dB(A) and the '
              'limit of 85 dB(A)', occupational.nho01_judgement(NEN))
    return steps


def outdoor_level(Lw, distance, alpha, sourceHeight=1., receiverHeight=1.5,
                  ground=(0., 0., 0.)):
    """
    Octave-band levels at a receiver outdoors by ISO 9613-2, term by
    term, with no barrier.

    Parameters (default), (type):
    ------------------------------

        * Lw (), (array-like):
            sound power level of the source in the eight octave bands
            from 63 Hz to 8 kHz, in dB;

        * distance (), (float):
            distance from the source to the receiver, in metres;

        * alpha (), (array-like):
            atmospheric attenuation coefficient of each band, in dB/km,
            e.g. `pytta.iso9613_2.table_alpha(20, 70)`;

        * sourceHeight, receiverHeight (1., 1.5), (float):
            heights above the ground, in metres;

        * ground ((0., 0., 0.)), (tuple):
            ground factors of the source, receiver and middle regions:
            0 for hard ground and 1 for porous ground;

    Return (type):
    --------------

        * steps (Steps):
            the calculation. Its result is the A-weighted level.
    """
    Lw = np.asarray(Lw, dtype=float)
    steps = Steps('Sound level outdoors, ISO 9613-2')
    Adiv = steps.add('Adiv', 'Geometrical divergence, Equation (7): '
                     '20 lg(d / 1 m) + 11',
                     float(iso9613_2.divergence(distance)), 'dB')
    Aatm = steps.add('Aatm', 'Atmospheric absorption, Equation (8): '
                     'alpha d / 1000', iso9613_2.atmospheric(alpha,
                                                             distance), 'dB')
    Agr = steps.add('Agr', 'Ground effect, Table 3 and Equation (9)',
                    iso9613_2.ground(distance, sourceHeight, receiverHeight,
                                     *ground), 'dB')
    A = steps.add('A', 'Total attenuation, Equation (4)', Adiv + Aatm + Agr,
                  'dB')
    levels = steps.add('LfT', 'Level of each band, Equation (3): Lw - A',
                       Lw - A, 'dB')
    steps.add('LAT', 'A-weighted level, Equation (5)',
              iso9613_2.a_weighted_level(levels), 'dB(A)')
    return steps


class StepsViewer(object):
    """
    Window that shows a calculation one step at a time.

    'Next' shows one more step and 'All' shows the rest, so that a
    student can work out each step before seeing it.

    Parameters (default), (type):
    ------------------------------

        * steps (), (Steps):
            the calculation;

        * show (True), (bool):
            open the window. False is for scripts and tests, where the
            steps are shown with `next` and `all`.

    Attributes:
    ------------

        * shown: number of steps on the window.
    """

    def __init__(self, steps, show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.steps = steps
        self.shown = 0
        self.figure = plt.figure(figsize=(9, 0.55 * len(steps) + 2.5))
        grid = self.figure.add_gridspec(2, 2, height_ratios=(1, 0.08),
                                        left=0.04, right=0.96, top=0.93,
                                        bottom=0.04)
        self.axes = self.figure.add_subplot(grid[0, :])
        self.axes.set_axis_off()
        self.axes.set_title(steps.title, fontsize=11, loc='left')
        self._text = self.axes.text(0, 1, '', va='top', ha='left',
                                    fontsize=9, family='monospace',
                                    wrap=True)
        self._nextButton = Button(self.figure.add_subplot(grid[1, 0]),
                                  'Next')
        self._nextButton.on_clicked(lambda event: self.next())
        self._allButton = Button(self.figure.add_subplot(grid[1, 1]), 'All')
        self._allButton.on_clicked(lambda event: self.all())
        if show:
            plt.show(block=False)

    def _write(self):
        self._text.set_text('\n'.join(self.steps.lines(self.shown)))
        self.figure.canvas.draw_idle()

    def next(self):
        """Show one more step. Returns the number of steps shown."""
        self.shown = min(self.shown + 1, len(self.steps))
        self._write()
        return self.shown

    def all(self):
        """Show every step."""
        self.shown = len(self.steps)
        self._write()

    def close(self):
        """Close the window."""
        import matplotlib.pyplot as plt
        plt.close(self.figure)
