# -*- coding: utf-8 -*-
"""
Speech-in-noise test: the speech reception threshold (SRT), the
signal-to-noise ratio at which a listener understands half of the words.

Sentences are played in noise, and the listener repeats what was heard.
The level of the speech against the noise follows the answers: it goes
down after a sentence that was mostly understood and up after one that
was not, so the test settles around the ratio of 50 % intelligibility,
in some twenty sentences. The noise has the long-term spectrum of the
speech itself, so that the ratio is the same at every frequency.

    * `speech_shaped_noise` makes that noise from the speech material;
    * `mix` adds speech and noise at a signal-to-noise ratio;
    * `AdaptiveSRT` is the procedure: it gives the ratio of the next
      sentence and takes the fraction of words that were right;
    * `simulated_listener` answers in place of a person, from a
      psychometric function;
    * `SpeechTest` is the window of a real test, with the sentences that
      the user gives it;
    * `SpeechTestPanel` runs the procedure with the simulated listener,
      to see how it converges.

No speech material comes with PyTTa. A test needs recorded sentences of
equal difficulty, which is what a validated corpus is (matrix tests,
HINT, and the lists of each language). With other sentences the window
works and the number it gives is not a clinical SRT.

The procedure is the usual adaptive one, after Plomp and Mimpen (1979)
and the hearing in noise test (HINT): one step down or up after each
sentence, a larger step until the first reversal, and the mean of the
ratios after it. It was written from memory of that literature, not
from ISO 8253-3, and the tests check its convergence.

Available:

    >>> pytta.speechtest.speech_shaped_noise(speech, numSamples)
    >>> pytta.speechtest.mix(speech, noise, snr)
    >>> pytta.speechtest.AdaptiveSRT(numTrials, start, steps)
    >>> pytta.speechtest.simulated_listener(srt, slope)
    >>> pytta.speechtest.SpeechTest(sentences, samplingRate)
    >>> pytta.speechtest.SpeechTestPanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['speech_shaped_noise', 'mix', 'AdaptiveSRT',
           'simulated_listener', 'SpeechTest', 'SpeechTestPanel']


def _rms(x):
    return np.sqrt(np.mean(np.asarray(x, dtype=float)**2))


def speech_shaped_noise(speech, numSamples, seed=None):
    """
    Stationary noise with the long-term spectrum of a speech material.

    Parameters (default), (type):
    ------------------------------

        * speech (), (array-like | list):
            the speech, one array, or a list of sentences, which are
            joined;

        * numSamples (), (int):
            length of the noise;

        * seed (None), (int):
            seed of the random phases;

    Return (type):
    --------------

        * noise (ndarray):
            noise with the magnitude spectrum of the speech and random
            phases, and with its rms value.
    """
    if isinstance(speech, (list, tuple)):
        speech = np.concatenate([np.asarray(s, dtype=float) for s in speech])
    speech = np.asarray(speech, dtype=float)
    # The power spectrum of the speech, smoothed over blocks, sets the
    # magnitude of the noise at each frequency.
    block = int(min(2048, speech.size))
    count = max(speech.size // block, 1)
    power = np.mean(np.abs(np.fft.rfft(
        speech[:count * block].reshape(count, block)
        * np.hanning(block), axis=1))**2, axis=0)
    rng = np.random.default_rng(seed)
    frequency = np.fft.rfftfreq(numSamples)
    magnitude = np.sqrt(np.interp(frequency, np.fft.rfftfreq(block), power))
    phase = rng.uniform(0., 2 * np.pi, frequency.size)
    noise = np.fft.irfft(magnitude * np.exp(1j * phase), numSamples)
    return noise * _rms(speech) / _rms(noise)


def mix(speech, noise, snr):
    """
    Speech in noise at a signal-to-noise ratio, in dB, between their
    rms values. The noise keeps its level and the speech is scaled, as
    in a test with fixed noise. The noise is cut to the length of the
    speech, or repeated.
    """
    speech = np.asarray(speech, dtype=float)
    noise = np.resize(np.asarray(noise, dtype=float), speech.size)
    gain = _rms(noise) / _rms(speech) * 10**(snr / 20)
    return gain * speech + noise


class AdaptiveSRT(object):
    """
    The adaptive procedure for the speech reception threshold.

    Parameters (default), (type):
    ------------------------------

        * numTrials (20), (int):
            number of sentences;

        * start (0.), (float):
            signal-to-noise ratio of the first sentence, in dB;

        * steps (4., 2.), (tuple):
            step until the first reversal and after it, in dB;

        * target (0.5), (float):
            the ratio goes down after a sentence with at least this
            fraction of its words right, and up otherwise.

    Attributes:
    -----------

        * snr: ratio of the next sentence, in dB;
        * track: ratio of each sentence presented;
        * scores: fraction of words right in each one;
        * finished: True after the last sentence.
    """

    def __init__(self, numTrials=20, start=0., steps=(4., 2.), target=0.5):
        self.numTrials, self.steps, self.target = numTrials, steps, target
        self.snr = float(start)
        self.track, self.scores = [], []
        self._direction, self._reversed = 0, None

    @property
    def finished(self):
        return len(self.track) >= self.numTrials

    def answer(self, fractionCorrect):
        """
        Give the fraction of the words of the sentence just presented
        that the listener had right, from 0 to 1. The ratio of the next
        sentence is then in `snr`.
        """
        if self.finished:
            raise RuntimeError("The test has ended.")
        self.track.append(self.snr)
        self.scores.append(float(fractionCorrect))
        direction = -1 if fractionCorrect >= self.target else 1
        if self._direction and direction != self._direction \
                and self._reversed is None:
            self._reversed = len(self.track) - 1
        self._direction = direction
        step = self.steps[0] if self._reversed is None else self.steps[1]
        self.snr += direction * step
        return self.snr

    def result(self):
        """
        Speech reception threshold, in dB: the mean of the ratios from
        the first reversal on, with the ratio that the next sentence
        would have had. None before a reversal.
        """
        if self._reversed is None:
            return None
        return float(np.mean(self.track[self._reversed:] + [self.snr]))


def simulated_listener(srt=-6., slope=0.15, numWords=5, seed=None):
    """
    A listener for the procedure.

    Parameters (default), (type):
    ------------------------------

        * srt (-6.), (float):
            ratio at which half of the words are understood, in dB;

        * slope (0.15), (float):
            slope of the intelligibility at that point, as a fraction
            per dB. Sentences in noise have 0.10 to 0.20;

        * numWords (5), (int):
            words scored in each sentence;

        * seed (None), (int):
            seed of the random answers;

    Return (type):
    --------------

        * respond (function):
            respond(snr) -> fraction of the words right, a multiple of
            1 / numWords, drawn from a logistic psychometric function.
    """
    rng = np.random.default_rng(seed)

    def respond(snr):
        probability = 1 / (1 + np.exp(-4 * slope * (snr - srt)))
        return rng.binomial(numWords, probability) / numWords
    return respond


class SpeechTest(object):
    """
    Window of a speech-in-noise test with the sentences of the user.

    Each sentence is played in the noise at the ratio of the procedure.
    The experimenter, who has the text, clicks the number of words that
    the listener repeated right, and the next sentence follows. At the
    end the window shows the threshold.

    Parameters (default), (type):
    ------------------------------

        * sentences (), (list):
            (samples, text) for each sentence: the recording as an
            array and its text, whose words are counted for the score;

        * samplingRate (), (int):
            sampling rate of the recordings, in Hz;

        * procedure (None), (AdaptiveSRT):
            None takes one sentence for each given, starting at 0 dB;

        * noiseLevel (0.05), (float):
            rms of the noise sent to the sound card, of a full scale of
            1. It sets the loudness of the whole test;

        * seed (0), (int):
            seed of the noise;

        * show (True), (bool):
            open the window. False builds it for a script or a test.

    Attributes:
    -----------

        * procedure: the `AdaptiveSRT` of the test;
        * figure, buttons: the window and its score buttons.
    """

    def __init__(self, sentences, samplingRate, procedure=None,
                 noiseLevel=0.05, seed=0, show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        if not sentences:
            raise ValueError("At least one sentence is needed.")
        self.sentences = [(np.asarray(samples, dtype=float), text)
                          for samples, text in sentences]
        self.samplingRate = samplingRate
        self.procedure = procedure or AdaptiveSRT(len(self.sentences))
        longest = max(samples.size for samples, _ in self.sentences)
        self.noise = speech_shaped_noise(
            [samples for samples, _ in self.sentences],
            longest + samplingRate, seed)
        self.noise *= noiseLevel / _rms(self.noise)
        self._index = 0
        self.figure = plt.figure(figsize=(9, 5.5))
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title(
                'Speech-in-noise test')
        grid = self.figure.add_gridspec(3, 1, height_ratios=(0.5, 3, 0.6),
                                        hspace=0.5, left=0.1, right=0.95,
                                        top=0.95, bottom=0.06)
        self._textAxes = self.figure.add_subplot(grid[0])
        self._textAxes.axis('off')
        self._text = self._textAxes.text(0.5, 0.5, '', ha='center',
                                         va='center', fontsize=12)
        self.axes = self.figure.add_subplot(grid[1])
        most = max(len(text.split()) for _, text in self.sentences)
        row = grid[2].subgridspec(1, most + 2, wspace=0.15)
        self.buttons = {}
        play = Button(self.figure.add_subplot(row[0]), 'Play')
        play.on_clicked(lambda event: self.play())
        self.buttons['play'] = play
        for count in range(most + 1):
            button = Button(self.figure.add_subplot(row[count + 1]),
                            str(count))
            button.on_clicked(lambda event, count=count: self.score(count))
            self.buttons[count] = button
        self._draw()
        if show:
            plt.show(block=False)

    def current(self):
        """The sentence being presented: (samples, text), or None at
        the end."""
        if self.procedure.finished or self._index >= len(self.sentences):
            return None
        return self.sentences[self._index]

    def stimulus(self):
        """The sound of the current sentence in the noise, which starts
        half a second before the speech and ends half a second after."""
        samples, _ = self.current()
        lead = self.samplingRate // 2
        padded = np.concatenate([np.zeros(lead), samples, np.zeros(lead)])
        noise = self.noise[:padded.size]
        gain = _rms(noise) / _rms(samples) * 10**(self.procedure.snr / 20)
        return gain * padded + noise

    def play(self):
        """Play the current sentence in the noise."""
        import sounddevice
        if self.current() is not None:
            sounddevice.play(np.clip(self.stimulus(), -1., 1.),
                             self.samplingRate)

    def score(self, wordsCorrect):
        """Give the number of words that were right in the current
        sentence, and go to the next one."""
        sentence = self.current()
        if sentence is None:
            return
        total = len(sentence[1].split())
        self.procedure.answer(min(wordsCorrect, total) / total)
        self._index += 1
        self._draw()
        self.figure.canvas.draw_idle()

    def _draw(self):
        sentence = self.current()
        result = self.procedure.result()
        if sentence is None:
            self._text.set_text('End of the test. SRT = %s'
                                % ('%.1f dB' % result if result is not None
                                   else 'not reached'))
        else:
            self._text.set_text('%d / %d   %+.0f dB:   %s' % (
                self._index + 1, len(self.sentences), self.procedure.snr,
                sentence[1]))
        self.axes.clear()
        track = self.procedure.track
        self.axes.plot(np.arange(1, len(track) + 1), track, 'o-', color='C0')
        if result is not None:
            self.axes.axhline(result, color='C3', linestyle='--')
        self.axes.set_xlim(0.5, self.procedure.numTrials + 0.5)
        self.axes.set_xlabel('Sentence')
        self.axes.set_ylabel('Signal-to-noise ratio [dB]')

    def close(self):
        import matplotlib.pyplot as plt
        plt.close(self.figure)


class SpeechTestPanel(Demo):
    """
    The adaptive procedure with a simulated listener: the track of the
    signal-to-noise ratio along the sentences, and the psychometric
    function of the listener with the threshold found. A shallower
    function, or fewer sentences, spreads the result.
    """

    title = 'Speech-in-noise test'
    figureSize = (10.5, 7)
    sliders = (('srt', 'True SRT of the listener [dB]', -15., 5., -7., 0.5),
               ('slope', 'Slope at the SRT [%/dB]', 4., 25., 15., 1.),
               ('trials', 'Sentences', 10., 40., 20., 1.),
               ('run', 'Run (another listener of the same kind)', 0., 50.,
                0., 1.))

    def build(self, area):
        grid = area.subgridspec(1, 2, wspace=0.3, width_ratios=(1.5, 1))
        self.trackAxes = self.figure.add_subplot(grid[0])
        self.functionAxes = self.figure.add_subplot(grid[1])

    def run_test(self, seed):
        """One test with the listener of the panel; returns the
        procedure after its last sentence."""
        listener = simulated_listener(self.values['srt'],
                                      self.values['slope'] / 100., seed=seed)
        procedure = AdaptiveSRT(int(self.values['trials']))
        while not procedure.finished:
            procedure.answer(listener(procedure.snr))
        return procedure

    def draw(self):
        procedure = self.run_test(int(self.values['run']))
        self.result = procedure.result()
        # The spread of the result over a hundred such tests.
        results = [self.run_test(seed).result() for seed in range(100, 200)]
        results = [value for value in results if value is not None]
        self.spread = float(np.std(results))
        self.mean = float(np.mean(results))
        axes = self.trackAxes
        axes.clear()
        order = np.arange(1, len(procedure.track) + 1)
        axes.plot(order, procedure.track, 'o-', color='C0', label='track')
        axes.axhline(self.values['srt'], color='0.6', linewidth=3,
                     label='true SRT')
        if self.result is not None:
            axes.axhline(self.result, color='C3', linestyle='--',
                         label='SRT found')
        axes.set_xlabel('Sentence')
        axes.set_ylabel('Signal-to-noise ratio [dB]')
        axes.set_title('Found %s dB; a hundred tests: %.1f +- %.1f dB' % (
            '%.1f' % self.result if self.result is not None else 'no',
            self.mean, self.spread), fontsize=9)
        axes.legend(loc='upper right', fontsize=8)
        axes = self.functionAxes
        axes.clear()
        snr = np.linspace(self.values['srt'] - 12, self.values['srt'] + 12,
                          200)
        axes.plot(snr, 100 / (1 + np.exp(-4 * self.values['slope'] / 100.
                                         * (snr - self.values['srt']))),
                  color='C0')
        axes.axhline(50, color='0.6', linestyle=':')
        axes.set_xlabel('Signal-to-noise ratio [dB]')
        axes.set_ylabel('Words understood [%]')
