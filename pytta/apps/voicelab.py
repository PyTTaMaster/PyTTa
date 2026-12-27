# -*- coding: utf-8 -*-
"""
Voice editor: an interactive window for the analysis of a recorded voice.

The window shows the waveform with the glottal pulses and, under it, the
spectrogram with the pitch contour, the formants and the intensity drawn
over it, in the manner of the sound editor of Praat. The analysis is the
one of `pytta.voice`.

With the mouse:

    * drag over the waveform or the spectrogram to select a stretch;
    * click to put the cursor, and read the time, the pitch, the
      intensity and the formants at that instant in the line under the
      plots.

With the buttons, or the keys in brackets:

    * Sel [n]: zoom to the selection;
    * All [a]: show the whole sound;
    * In [i] and Out [o]: zoom in and out around the middle;
    * Play [space]: play the selection, or what is in view;
    * Report [r]: voice report of the selection, or of what is in view:
      pitch, jitter, shimmer, harmonics-to-noise ratio and formants.

The boxes on the right show and hide the pitch, the formants, the
intensity and the pulses.

    >>> import pytta
    >>> voice = pytta.read_wav('vowel.wav')
    >>> editor = pytta.apps.voicelab.VoiceEditor(voice)

Everything that the window does is also a method of the editor
(`select`, `zoom`, `cursor`, `report`, `show`, `play`), so that it can be
driven from a script.

Not included: annotation tiers (TextGrid), editing of the sound and
scripting, which Praat has.
"""

import numpy as np
import scipy.signal as ss

from pytta import voice as _voice


__all__ = ['VoiceEditor']

_LAYERS = ('Pitch', 'Formants', 'Intensity', 'Pulses')


class VoiceEditor(object):
    """
    Interactive window for the analysis of a voice.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            sound with one channel;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

        * floor, ceiling (75., 600.), (float):
            limits of the pitch analysis, in Hz. For a male voice
            75 to 300 Hz is usual, and for a female voice 100 to 500 Hz;

        * maxFormant (5500.), (float):
            highest formant sought, in Hz: about 5000 for a male voice
            and 5500 for a female voice;

        * viewRange (5000.), (float):
            highest frequency of the spectrogram, in Hz;

        * dynamicRange (70.), (float):
            range of the spectrogram below its highest level, in dB;

        * show (True), (bool):
            open the window. False builds the figure without showing
            it, for scripts and tests.

    Attributes:
    ------------

        * figure: the matplotlib figure;
        * selection: (start, end) in seconds, or None;
        * pitch, intensity, formants, pulses: the analyses, as returned
          by the functions of `pytta.voice`.
    """

    def __init__(self, signal, samplingRate=None, floor=75., ceiling=600.,
                 maxFormant=5500., viewRange=5000., dynamicRange=70.,
                 show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, SpanSelector

        self.sound, self.samplingRate = _voice._mono(signal, samplingRate)
        self.duration = self.sound.size / self.samplingRate
        self.floor, self.ceiling = float(floor), float(ceiling)
        self.maxFormant = float(maxFormant)
        self.selection = None
        self._cursor = None

        self.pitch = _voice.pitch(self.sound, self.samplingRate, floor,
                                  ceiling)
        self.intensity = _voice.intensity(self.sound, self.samplingRate,
                                          min(100., 4 * floor / 3))
        self.formants = _voice.formants(self.sound, self.samplingRate,
                                        maxFormant)
        self.pulses = _voice.pulses(self.sound, self.samplingRate, floor,
                                    ceiling, self.pitch[:2])

        self.figure = plt.figure(figsize=(11, 7))
        self.figure.canvas.manager.set_window_title('PyTTa voice editor') \
            if self.figure.canvas.manager is not None else None
        grid = self.figure.add_gridspec(
            3, 2, height_ratios=(1, 2, 1.1), width_ratios=(1, 0.13),
            left=0.07, right=0.985, top=0.97, bottom=0.03, hspace=0.12,
            wspace=0.14)
        self.waveAxes = self.figure.add_subplot(grid[0, 0])
        self.spectrumAxes = self.figure.add_subplot(grid[1, 0],
                                                    sharex=self.waveAxes)
        self.textAxes = self.figure.add_subplot(grid[2, 0])
        self.textAxes.set_axis_off()

        # Waveform and pulses.
        time = np.arange(self.sound.size) / self.samplingRate
        self.waveAxes.plot(time, self.sound, color='0.15', linewidth=0.6)
        peak = np.max(np.abs(self.sound)) or 1.
        self._artists = {
            'Pulses': [self.waveAxes.vlines(self.pulses, -peak, peak,
                                            color='tab:blue',
                                            linewidth=0.4, alpha=0.6)]}
        self.waveAxes.set_ylim(-1.05 * peak, 1.05 * peak)
        self.waveAxes.set_ylabel('Amplitude')
        self.waveAxes.tick_params(labelbottom=False)

        # Wide-band spectrogram: Gaussian window with 5 ms of effective
        # length, on the sound pre-emphasized by 6 dB per octave.
        emphasized = np.r_[self.sound[0], np.diff(self.sound)]
        numSamples = max(int(round(0.010 * self.samplingRate)), 16)
        freq, frames, power = ss.spectrogram(
            emphasized, self.samplingRate,
            window=('gaussian', numSamples / 6), nperseg=numSamples,
            noverlap=numSamples - max(int(self.samplingRate * 0.002), 1),
            nfft=max(1024, int(2**np.ceil(np.log2(numSamples)))),
            mode='psd')
        shown = freq <= viewRange
        with np.errstate(divide='ignore'):
            level = 10 * np.log10(power[shown])
        top = np.max(level[np.isfinite(level)]) if np.any(
            np.isfinite(level)) else 0.
        self.spectrumAxes.pcolormesh(frames, freq[shown], level,
                                     cmap='Greys', shading='auto',
                                     vmin=top - dynamicRange, vmax=top)
        self.spectrumAxes.set_ylim(0, viewRange)
        self.spectrumAxes.set_ylabel('Frequency [Hz]')
        self.spectrumAxes.set_xlabel('Time [s]')

        # Formants, pitch and intensity over the spectrogram.
        formantTimes, formantFrequency, _ = self.formants
        self._artists['Formants'] = [self.spectrumAxes.plot(
            formantTimes, formantFrequency, linestyle='none', marker='.',
            markersize=2.5, color='tab:red')][0]
        self.pitchAxes = self.spectrumAxes.twinx()
        self._artists['Pitch'] = self.pitchAxes.plot(
            self.pitch[0], self.pitch[1], color='tab:blue', linewidth=1.8)
        self.pitchAxes.set_ylim(self.floor, self.ceiling)
        self.pitchAxes.set_ylabel('Pitch [Hz]', color='tab:blue')
        self.pitchAxes.tick_params(axis='y', colors='tab:blue')
        self.intensityAxes = self.spectrumAxes.twinx()
        self.intensityAxes.set_axis_off()
        self._artists['Intensity'] = self.intensityAxes.plot(
            self.intensity[0], self.intensity[1], color='goldenrod',
            linewidth=1.4)
        finite = self.intensity[1][np.isfinite(self.intensity[1])]
        if finite.size:
            self.intensityAxes.set_ylim(np.max(finite) - 50,
                                        np.max(finite) + 5)
        self.waveAxes.set_xlim(0, self.duration)

        # Selection, cursor and the line of values.
        self._spans = [ax.axvspan(0, 0, color='tab:orange', alpha=0.25,
                                  visible=False)
                       for ax in (self.waveAxes, self.spectrumAxes)]
        self._lines = [ax.axvline(0, color='tab:red', linewidth=0.8,
                                  visible=False)
                       for ax in (self.waveAxes, self.spectrumAxes)]
        self._status = self.textAxes.text(0, 0.8, '', va='top', ha='left',
                                          family='monospace', fontsize=9)
        self._reportText = self.textAxes.text(0, 0.62, '', va='top',
                                              ha='left',
                                              family='monospace',
                                              fontsize=9)

        # Widgets. They are kept as attributes: matplotlib drops the
        # ones that nothing refers to.
        self._selectors = [SpanSelector(ax, self._dragged, 'horizontal',
                                        useblit=False, interactive=False)
                           for ax in (self.waveAxes, self.pitchAxes,
                                      self.intensityAxes)]
        side = grid[0:2, 1].subgridspec(8, 1, hspace=0.25)
        self._buttons = {}
        actions = (('Sel', self.zoom_selection), ('All', self.zoom_all),
                   ('In', self.zoom_in), ('Out', self.zoom_out),
                   ('Play', self.play), ('Report', self.report))
        for row, (label, action) in enumerate(actions):
            button = Button(self.figure.add_subplot(side[row]), label)
            button.on_clicked(lambda event, action=action: action())
            self._buttons[label] = button
        self._checkAxes = self.figure.add_subplot(side[6:8])
        self._checks = CheckButtons(self._checkAxes, _LAYERS,
                                    [True] * len(_LAYERS))
        self._checks.on_clicked(lambda label: self.show(
            label, not self.is_shown(label), fromWidget=True))
        self.figure.canvas.mpl_connect('button_release_event',
                                       self._clicked)
        self.figure.canvas.mpl_connect('key_press_event', self._key)
        self._write_status()
        if show:
            plt.show(block=False)

    # View --------------------------------------------------------------

    def zoom(self, start, end):
        """Show the sound between `start` and `end`, in seconds."""
        start, end = max(float(start), 0.), min(float(end), self.duration)
        if end - start < 2 / self.samplingRate:
            return
        self.waveAxes.set_xlim(start, end)
        self.figure.canvas.draw_idle()

    def zoom_selection(self):
        """Show the selection, if there is one."""
        if self.selection is not None:
            self.zoom(*self.selection)

    def zoom_all(self):
        """Show the whole sound."""
        self.zoom(0., self.duration)

    def zoom_in(self):
        """Show half of what is in view, around its middle."""
        start, end = self.view
        quarter = (end - start) / 4
        self.zoom(start + quarter, end - quarter)

    def zoom_out(self):
        """Show twice what is in view, around its middle."""
        start, end = self.view
        half = (end - start) / 2
        self.zoom(start - half, end + half)

    @property
    def view(self):
        """(start, end) of what is in view, in seconds."""
        return tuple(float(t) for t in self.waveAxes.get_xlim())

    def is_shown(self, layer):
        """Whether 'Pitch', 'Formants', 'Intensity' or 'Pulses' is
        drawn."""
        return bool(self._artists[layer][0].get_visible())

    def show(self, layer, visible=True, fromWidget=False):
        """Draw or hide 'Pitch', 'Formants', 'Intensity' or 'Pulses'."""
        if layer not in self._artists:
            raise ValueError("The layers are %s." % (_LAYERS,))
        for artist in self._artists[layer]:
            artist.set_visible(bool(visible))
        if not fromWidget:
            index = _LAYERS.index(layer)
            if self._checks.get_status()[index] != bool(visible):
                self._checks.eventson = False
                self._checks.set_active(index)
                self._checks.eventson = True
        self.figure.canvas.draw_idle()

    # Selection and cursor ----------------------------------------------

    def select(self, start=None, end=None):
        """Select the stretch between `start` and `end`, in seconds.
        With no arguments the selection is removed."""
        if start is None or end is None:
            self.selection = None
        else:
            start, end = sorted((max(float(start), 0.),
                                 min(float(end), self.duration)))
            self.selection = (start, end) if end > start else None
        for span in self._spans:
            span.set_visible(self.selection is not None)
            if self.selection is not None:
                span.set_x(self.selection[0])
                span.set_width(self.selection[1] - self.selection[0])
        self._write_status()
        self.figure.canvas.draw_idle()

    def cursor(self, time):
        """
        Put the cursor at `time`, in seconds, and return the values
        there: a dict with 'time', 'pitch' in Hz (nan where unvoiced),
        'intensity' in dB and 'formants' in Hz.
        """
        time = min(max(float(time), 0.), self.duration)
        self._cursor = time
        for line in self._lines:
            line.set_xdata([time, time])
            line.set_visible(True)
        values = self._values_at(time)
        self._write_status()
        self.figure.canvas.draw_idle()
        return values

    def _values_at(self, time):
        pitchTimes, pitchFrequency, _ = self.pitch
        k = int(np.argmin(np.abs(pitchTimes - time)))
        near = abs(pitchTimes[k] - time) <= (pitchTimes[1] - pitchTimes[0]
                                             if pitchTimes.size > 1 else 1)
        formantTimes, formantFrequency, _ = self.formants
        return {'time': time,
                'pitch': float(pitchFrequency[k]) if near else np.nan,
                'intensity': float(np.interp(time, *self.intensity)),
                'formants': formantFrequency[
                    int(np.argmin(np.abs(formantTimes - time)))].copy()}

    def _write_status(self):
        parts = []
        if self._cursor is not None:
            values = self._values_at(self._cursor)
            pitch = '%.1f Hz' % values['pitch'] \
                if np.isfinite(values['pitch']) else 'unvoiced'
            formants = ' '.join('F%d %.0f' % (n + 1, f) for n, f
                                in enumerate(values['formants'][:4])
                                if np.isfinite(f))
            parts.append('t = %.4f s   pitch %s   intensity %.1f dB   %s'
                         % (values['time'], pitch, values['intensity'],
                            formants))
        if self.selection is not None:
            parts.append('selection %.4f to %.4f s (%.4f s)'
                         % (self.selection + (self.selection[1]
                                              - self.selection[0],)))
        self._status.set_text('     '.join(parts) or
                              'Drag to select, click for the values at '
                              'an instant.')

    # Actions -----------------------------------------------------------

    def _stretch(self):
        return self.selection if self.selection is not None else self.view

    def play(self):
        """Play the selection, or what is in view, on the default output
        device."""
        import sounddevice
        start, end = self._stretch()
        i0 = max(int(start * self.samplingRate), 0)
        i1 = min(int(end * self.samplingRate), self.sound.size)
        peak = np.max(np.abs(self.sound)) or 1.
        sounddevice.play(self.sound[i0:i1] / max(peak, 1.),
                         int(self.samplingRate))

    def report(self):
        """
        Voice report of the selection, or of what is in view: the dict
        of `pytta.voice.report`, also written under the plots.
        """
        start, end = self._stretch()
        start, end = max(start, 0.), min(end, self.duration)
        result = _voice.report(self.sound, self.samplingRate, start, end,
                               self.floor, self.ceiling, self.maxFormant)
        self._reportText.set_text(self.format_report(result, start, end))
        self.figure.canvas.draw_idle()
        return result

    @staticmethod
    def format_report(result, start, end):
        """The text of a voice report, as shown in the window."""
        pitch, jitter, shimmer = (result['pitch'], result['jitter'],
                                  result['shimmer'])
        formants = '  '.join('F%d %.0f Hz' % (n + 1, f) for n, f
                             in enumerate(result['formants'][:4])
                             if np.isfinite(f))
        return ('Voice report, %.3f to %.3f s (%.3f s)\n'
                'Pitch     median %.1f Hz  mean %.1f Hz  sd %.1f Hz  '
                'min %.1f Hz  max %.1f Hz\n'
                'Voicing   %d pulses, %.1f %% of the frames unvoiced\n'
                'Jitter    local %.3f %%  rap %.3f %%  ppq5 %.3f %%  '
                'ddp %.3f %%\n'
                'Shimmer   local %.3f %%  (%.3f dB)  apq3 %.3f %%  '
                'apq5 %.3f %%  dda %.3f %%\n'
                'Harmonics-to-noise ratio  %.2f dB\n'
                'Formants  %s'
                % (start, end, result['duration'], pitch['median'],
                   pitch['mean'], pitch['std'], pitch['min'], pitch['max'],
                   result['numPulses'], 100 * result['unvoiced'],
                   100 * jitter['local'], 100 * jitter['rap'],
                   100 * jitter['ppq5'], 100 * jitter['ddp'],
                   100 * shimmer['local'], shimmer['localdB'],
                   100 * shimmer['apq3'], 100 * shimmer['apq5'],
                   100 * shimmer['dda'], result['hnr'], formants))

    # Events ------------------------------------------------------------

    def _dragged(self, start, end):
        if abs(end - start) > 2 / self.samplingRate:
            self.select(start, end)

    def _clicked(self, event):
        plots = (self.waveAxes, self.spectrumAxes, self.pitchAxes,
                 self.intensityAxes)
        if event.inaxes in plots and event.xdata is not None \
                and event.button == 1:
            self.cursor(event.xdata)

    def _key(self, event):
        actions = {'n': self.zoom_selection, 'a': self.zoom_all,
                   'i': self.zoom_in, 'o': self.zoom_out,
                   ' ': self.play, 'r': self.report}
        if event.key in actions:
            actions[event.key]()
