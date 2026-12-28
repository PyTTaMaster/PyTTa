# -*- coding: utf-8 -*-
"""
Real-time analyzer: the spectrum, the one-third-octave levels, the
spectrogram and the level of what the sound card hears, live.

    >>> import pytta
    >>> analyzer = pytta.apps.analyzer.Analyzer()

The window reads blocks from the input of the sound card and shows, as
they come:

    * the spectrum, averaged with a time constant, with a peak hold
      line;
    * or the levels in one-third-octave bands;
    * the spectrogram of the last seconds;
    * the level: the running one with the time constant, the equivalent
      level since the start or the last reset, and the highest peak.

Levels are in dB relative to the full scale of the sound card. With
`calibration`, the level in dB that a full-scale sine reads on a
calibrated chain, they become sound pressure levels. A or Z frequency
weighting applies to everything shown.

When the sound card cannot be opened, the window runs on a simulated
input, a tone that glides over noise, and says so in its title, so that
it can be tried on any computer. A WAV file named at the foot of the
window, with the Load button, is analysed in place of either. The same class analyses any source of
blocks: `update(block)` takes one block at a time, which is how it is
tested and how a recording can be played through it.

Available:

    >>> pytta.apps.analyzer.a_weighting(frequency)
    >>> pytta.apps.analyzer.third_octave_levels(frequency, power)
    >>> pytta.apps.analyzer.Analyzer()
"""

import queue

import numpy as np


__all__ = ['a_weighting', 'third_octave_levels', 'Analyzer']


def a_weighting(frequency):
    """
    A-weighting, in dB, at any frequency, by the analytical expression
    of IEC 61672-1: 0 dB at 1 kHz, -19.1 dB at 100 Hz.
    """
    f2 = np.asarray(frequency, dtype=float)**2
    with np.errstate(divide='ignore'):
        response = 12194.**2 * f2**2 / (
            (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
            * (f2 + 12194.**2))
        return 20 * np.log10(response) + 2.00


def third_octave_levels(frequency, power, minFreq=25., maxFreq=20000.):
    """
    One-third-octave band levels from a power spectrum, by adding the
    lines inside each band.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies of the lines, in Hz;

        * power (), (array-like):
            mean square value of each line;

        * minFreq (25.), (float), maxFreq (20000.), (float):
            range of the centre frequencies, in Hz;

    Return (type):
    --------------

        * centres (ndarray):
            exact centre frequencies, 1000 x 10^(n / 10) Hz;

        * levels (ndarray):
            level of each band, in dB re 1. Bands narrower than the
            spacing of the lines, at low frequencies, hold no line and
            read -inf.
    """
    frequency = np.asarray(frequency, dtype=float)
    power = np.asarray(power, dtype=float)
    first = int(np.ceil(10 * np.log10(minFreq / 1000.) - 1e-9))
    last = int(np.floor(10 * np.log10(min(maxFreq, frequency[-1])
                                      / 1000.) + 1e-9))
    centres = 1000. * 10**(np.arange(first, last + 1) / 10.)
    edges = np.concatenate([centres * 10**-0.05, [centres[-1] * 10**0.05]])
    index = np.searchsorted(frequency, edges)
    sums = np.array([np.sum(power[index[i]:index[i + 1]])
                     for i in range(centres.size)])
    with np.errstate(divide='ignore'):
        return centres, 10 * np.log10(sums)


class Analyzer(object):
    """
    The window of the real-time analyzer.

    Parameters (default), (type):
    ------------------------------

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * blockSize (4096), (int):
            samples in each block: the frequency resolution is
            samplingRate / blockSize;

        * calibration (0.), (float):
            level, in dB, that a full-scale sine reads. 0 gives dB
            relative to full scale, with a full-scale sine at 0 dB;

        * timeConstant (0.125), (float):
            time constant of the running average, in seconds: 0.125 is
            the fast and 1 the slow weighting of a sound level meter;

        * weighting ('Z'), (str):
            'Z', none, or 'A';

        * view ('spectrum'), (str):
            'spectrum' or 'third octaves';

        * device (None), (int | str):
            input device of `sounddevice`, None for the default one;

        * show (True), (bool):
            open the window and start to analyse. False builds it and
            waits for `update` or `start`, for scripts and tests.

    Attributes:
    -----------

        * figure: the matplotlib figure;
        * simulated: True when the input is the simulated one;
        * level, equivalentLevel, peakLevel: the three readings, in dB;
        * frequency, spectrum, peakHold: the averaged spectrum and its
          highest values, in dB;
        * centres, bands: the one-third-octave levels.
    """

    def __init__(self, samplingRate=44100, blockSize=4096, calibration=0.,
                 timeConstant=0.125, weighting='Z', view='spectrum',
                 device=None, show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons

        self.samplingRate, self.blockSize = samplingRate, blockSize
        self.calibration, self.timeConstant = calibration, timeConstant
        self.weighting, self.view, self.device = weighting, view, device
        self.simulated = False
        # The look of the menu, when opened from it.
        from pytta.edu._demo import get_theme
        self._dark = get_theme() == 'dark'
        self._stream, self._timer, self._queue = None, None, queue.Queue()
        self._file, self._filePosition, self.message = None, 0, ''
        self._phase, self._blocks = 0., 0
        self.frequency = np.fft.rfftfreq(blockSize, 1 / samplingRate)
        self._window = np.hanning(blockSize)
        self.history = 120
        self.reset()

        self.figure = plt.figure(figsize=(11, 7))
        self._set_title()
        grid = self.figure.add_gridspec(2, 2, width_ratios=(1, 0.18),
                                        height_ratios=(1.2, 1), hspace=0.32,
                                        wspace=0.06, left=0.07, right=0.97,
                                        top=0.93, bottom=0.08)
        self.spectrumAxes = self.figure.add_subplot(grid[0, 0])
        self.spectrogramAxes = self.figure.add_subplot(grid[1, 0])
        side = grid[:, 1].subgridspec(5, 1, hspace=0.35,
                                      height_ratios=(1.2, 1, 1, 0.5, 1.6))
        self._widgets = {}
        for row, (name, label, options) in enumerate((
                ('view', 'View', ('spectrum', 'third octaves')),
                ('weighting', 'Weighting', ('Z', 'A')),
                ('timeConstant', 'Time', ('fast', 'slow')))):
            axes = self.figure.add_subplot(side[row])
            axes.set_title(label, fontsize=9)
            radio = RadioButtons(axes, options)
            radio.on_clicked(lambda value, name=name: self.set(name, value))
            self._widgets[name] = radio
        button = Button(self.figure.add_subplot(side[3]), 'Reset')
        button.on_clicked(lambda event: self.reset())
        self._widgets['reset'] = button
        self._readout = self.figure.add_subplot(side[4])
        self._readout.axis('off')
        self._text = self._readout.text(0., 0.9, '', va='top', fontsize=10,
                                        family='monospace')
        # At the foot of the window, a WAV file to analyse in place of
        # the sound card.
        from matplotlib.widgets import TextBox
        self._fileBox = TextBox(self.figure.add_axes([0.20, 0.006, 0.52,
                                                      0.03]),
                                'Sound file (.wav) ', initial='')
        loadButton = Button(self.figure.add_axes([0.74, 0.006, 0.08, 0.03]),
                            'Load')
        loadButton.on_clicked(lambda event: self._load_clicked())
        self._widgets['load'] = loadButton
        self._draw()
        if show:
            self.start()
            plt.show(block=False)

    # Analysis ------------------------------------------------------------

    def reset(self):
        """Start the averages, the peak hold, the equivalent level and
        the spectrogram again."""
        bins = self.blockSize // 2 + 1
        self._power = np.zeros(bins)
        self._hold = np.zeros(bins)
        self._energy, self._count, self._peak = 0., 0, 0.
        self._running = 0.
        self._rows = np.full((self.history, bins), 1e-12)
        self._started = False

    def set(self, name, value):
        """Change 'view' ('spectrum' or 'third octaves'), 'weighting'
        ('Z' or 'A') or 'timeConstant' (seconds, or 'fast' and
        'slow')."""
        if name == 'timeConstant':
            value = {'fast': 0.125, 'slow': 1.}.get(value, value)
        if name not in ('view', 'weighting', 'timeConstant'):
            raise ValueError("'%s' cannot be set." % name)
        setattr(self, name, value)
        if name == 'weighting':
            self.reset()
        self._draw()
        self.figure.canvas.draw_idle()

    def update(self, block, redraw=True):
        """
        Analyse one block of samples, of `blockSize` samples, with full
        scale at 1, and show the result.
        """
        block = np.asarray(block, dtype=float).reshape(-1)[:self.blockSize]
        if block.size < self.blockSize:
            block = np.concatenate([block,
                                    np.zeros(self.blockSize - block.size)])
        # Mean square value of each line, so that the lines of a band
        # add to its mean square value. The window is compensated for
        # its loss of power.
        spectrum = np.fft.rfft(block * self._window)
        power = 2 * np.abs(spectrum)**2 / (self.blockSize
                                           * np.sum(self._window**2))
        power[0] /= 2
        if self.weighting == 'A':
            power = power * 10**(a_weighting(self.frequency) / 10)
        duration = self.blockSize / self.samplingRate
        keep = np.exp(-duration / self.timeConstant) if self._started else 0.
        self._power = keep * self._power + (1 - keep) * power
        self._hold = np.maximum(self._hold, self._power)
        total = float(np.sum(power))
        self._running = keep * self._running + (1 - keep) * total
        self._energy += total
        self._count += 1
        self._peak = max(self._peak, float(np.max(np.abs(block))))
        self._rows = np.vstack([self._rows[1:], power])
        self._started = True
        if redraw:
            self._draw()
            self.figure.canvas.draw_idle()

    def _decibel(self, power):
        # A full-scale sine has a mean square value of 0.5.
        with np.errstate(divide='ignore'):
            return 10 * np.log10(np.asarray(power) / 0.5) + self.calibration

    @property
    def spectrum(self):
        return self._decibel(self._power)

    @property
    def peakHold(self):
        return self._decibel(self._hold)

    @property
    def level(self):
        return float(self._decibel(self._running))

    @property
    def equivalentLevel(self):
        return float(self._decibel(self._energy / max(self._count, 1)))

    @property
    def peakLevel(self):
        with np.errstate(divide='ignore'):
            return float(20 * np.log10(self._peak) + self.calibration)

    @property
    def centres(self):
        return third_octave_levels(self.frequency, self._power)[0]

    @property
    def bands(self):
        centres, levels = third_octave_levels(self.frequency, self._power)
        return levels - 10 * np.log10(0.5) + self.calibration

    def load_file(self, fileName):
        """
        Analyse a WAV file in place of the sound card: it is read, taken
        to one channel and to the sampling rate of the analyzer, and
        played through the analysis block by block, over and over, at
        the pace of the window. `file_block()` gives its next block,
        for a script.
        """
        from pytta.edu._demo import read_sound
        samples, _ = read_sound(fileName, self.samplingRate)
        if samples.size < self.blockSize:
            samples = np.concatenate([samples, np.zeros(self.blockSize
                                                        - samples.size)])
        self._file, self._filePosition = samples, 0
        self.fileName = fileName
        self.reset()
        self._set_title()
        self._draw()
        self.figure.canvas.draw_idle()

    def file_block(self):
        """The next block of the file that was loaded, starting again
        at its end."""
        start = self._filePosition
        block = self._file[start:start + self.blockSize]
        self._filePosition = start + self.blockSize
        if block.size < self.blockSize:
            self._filePosition = 0
            block = np.concatenate([block, np.zeros(self.blockSize
                                                    - block.size)])
        return block

    def _load_clicked(self):
        name = self._fileBox.text.strip()
        try:
            self.load_file(name)
        except Exception as error:
            self.message = 'could not load %s: %s' % (name or 'the file',
                                                      error)
            self.figure.suptitle('Real-time analyzer   (%s)' % self.message,
                                 fontsize=11)
            if self._dark:
                self._style()
            self.figure.canvas.draw_idle()

    # Drawing -------------------------------------------------------------

    def _set_title(self):
        title = 'Real-time analyzer' + (' (simulated input)'
                                        if self.simulated else '')
        if self._file is not None:
            title = 'Real-time analyzer (file)'
        self.figure.suptitle(title, fontsize=11)
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title(title)

    def _draw(self):
        top = self.calibration + 5
        axes = self.spectrumAxes
        axes.clear()
        if self.view == 'third octaves':
            centres, bands = self.centres, self.bands
            axes.bar(np.arange(centres.size),
                     np.maximum(bands, top - 100) - (top - 100),
                     bottom=top - 100, color='C0', width=0.8)
            shown = np.arange(0, centres.size, 3)
            axes.set_xticks(shown)
            axes.set_xticklabels(['%g' % round(centres[i]) if centres[i]
                                  < 1000 else '%gk' % round(centres[i]
                                                            / 1000, 1)
                                  for i in shown], fontsize=8)
        else:
            keep = self.frequency >= 20
            axes.semilogx(self.frequency[keep], self.peakHold[keep],
                          color='C3', linewidth=0.6, label='peak hold')
            axes.semilogx(self.frequency[keep], self.spectrum[keep],
                          color='C0', linewidth=0.9, label='spectrum')
            axes.set_xlim(20, self.samplingRate / 2)
            axes.legend(loc='upper right', fontsize=8)
        axes.set_ylim(top - 100, top)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Level [dB]')
        axes = self.spectrogramAxes
        axes.clear()
        duration = self.blockSize / self.samplingRate
        keep = self.frequency >= 20
        axes.pcolormesh(-duration * np.arange(self.history)[::-1],
                        self.frequency[keep],
                        self._decibel(self._rows[:, keep]).T,
                        shading='auto', cmap='magma', vmin=top - 90,
                        vmax=top - 10)
        axes.set_yscale('log')
        axes.set_xlabel('Time [s]')
        axes.set_ylabel('Frequency [Hz]')
        unit = 'dB' + ('' if self.weighting == 'Z' else '(A)')
        self._text.set_text('Level\n%7.1f %s\n\nLeq\n%7.1f %s\n\nPeak\n'
                            '%7.1f dB' % (self.level, unit,
                                          self.equivalentLevel, unit,
                                          self.peakLevel))
        if self._dark:
            self._style()

    def _style(self):
        from pytta.edu._demo import DARK
        self.figure.set_facecolor(DARK['background'])
        for text in self.figure.texts:
            text.set_color(DARK['text'])
        self._text.set_color(DARK['text'])
        for axes in self.figure.axes:
            axes.set_facecolor(DARK['axes'])
            for spine in axes.spines.values():
                spine.set_color(DARK['grid'])
            axes.tick_params(colors=DARK['faint'], which='both')
            axes.xaxis.label.set_color(DARK['text'])
            axes.yaxis.label.set_color(DARK['text'])
            axes.title.set_color(DARK['text'])
            legend = axes.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(DARK['background'])
                legend.get_frame().set_edgecolor(DARK['grid'])
                for text in legend.get_texts():
                    text.set_color(DARK['text'])
        for name in ('view', 'weighting', 'timeConstant'):
            for label in self._widgets[name].labels:
                label.set_color(DARK['text'])
        for name in ('reset', 'load'):
            button = self._widgets[name]
            button.color, button.hovercolor = DARK['axes'], DARK['grid']
            button.label.set_color(DARK['text'])
        self._fileBox.label.set_color(DARK['text'])
        self._fileBox.text_disp.set_color(DARK['text'])

    # Input ---------------------------------------------------------------

    def simulated_block(self):
        """One block of the simulated input: a tone that glides from
        200 Hz to 5 kHz and back every 8 s, 20 dB below full scale, over
        noise 50 dB below."""
        fs, size = self.samplingRate, self.blockSize
        time = (self._blocks * size + np.arange(size)) / fs
        self._blocks += 1
        frequency = 200. * 25.**(0.5 - 0.5 * np.cos(2 * np.pi * time / 8.))
        phase = self._phase + 2 * np.pi * np.cumsum(frequency) / fs
        self._phase = phase[-1] % (2 * np.pi)
        rng = np.random.default_rng(self._blocks)
        return 0.1 * np.sin(phase) + 0.003 * rng.standard_normal(size)

    def start(self):
        """Start to read the sound card, or the simulated input when it
        cannot be opened, and to update the window."""
        try:
            import sounddevice
            self._stream = sounddevice.InputStream(
                samplerate=self.samplingRate, blocksize=self.blockSize,
                channels=1, device=self.device,
                callback=lambda data, frames, time, status:
                self._queue.put(data[:, 0].copy()))
            self._stream.start()
            self.simulated = False
        except Exception:
            self._stream, self.simulated = None, True
        self._set_title()
        interval = int(1000 * self.blockSize / self.samplingRate)
        self._timer = self.figure.canvas.new_timer(interval=interval)
        self._timer.add_callback(self._tick)
        self._timer.start()

    def _tick(self):
        if self._file is not None:
            self.update(self.file_block())
            return
        if self.simulated:
            self.update(self.simulated_block())
            return
        block = None
        # Analyse every block that arrived, and draw once.
        while not self._queue.empty():
            block = self._queue.get()
            self.update(block, redraw=False)
        if block is not None:
            self._draw()
            self.figure.canvas.draw_idle()

    def stop(self):
        """Stop to read and to update. The window stays."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def close(self):
        """Stop and close the window."""
        import matplotlib.pyplot as plt
        self.stop()
        plt.close(self.figure)
