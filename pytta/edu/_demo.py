# -*- coding: utf-8 -*-
"""
Base of the interactive demonstrations of pytta.edu.

A demonstration is a matplotlib window with plots, a slider for each
number that the student can change, a set of buttons for each choice, and
a button to listen to the result when there is a sound. Everything the
window does is also a method (`set`, `play`, `sound`), so a demonstration
can be driven from a notebook or a script, and tested without a display.
"""

import numpy as np

from ._language import translate


#: Colours of the dark theme of the windows.
DARK = {'background': '#12161c', 'axes': '#1c232d', 'grid': '#2a3442',
        'text': '#e8edf2', 'faint': '#8794a3', 'accent': '#4fb3ff'}

_theme = ['light']


def set_theme(theme='light'):
    """
    Choose the look of the windows opened from here on: 'light', the
    plain look of matplotlib, good for a projector, or 'dark', the look
    of the menu of `pytta.apps.studio`. It returns the theme that was
    set before.
    """
    if theme not in ('light', 'dark'):
        raise ValueError("'theme' is 'light' or 'dark'.")
    previous = _theme[0]
    _theme[0] = theme
    return previous


def get_theme():
    """The theme that new windows take, 'light' or 'dark'."""
    return _theme[0]


def _is_dark_grey(colour):
    from matplotlib.colors import to_rgb
    try:
        red, green, blue = to_rgb(colour)
    except (ValueError, TypeError):
        return False
    return max(red, green, blue) - min(red, green, blue) < 0.08 \
        and red < 0.55


class Demo(object):
    """
    Base class of the demonstrations.

    A subclass states its controls and draws:

        * `title`: title of the window;
        * `sliders`: tuples (name, label, lowest, highest, start, step);
        * `choices`: tuples (name, label, options), the first option
          being the start;
        * `build(area)`: create the axes inside the matplotlib
          SubplotSpec `area`, once;
        * `draw()`: redraw the plots from `self.values`, at every change;
        * `sound()`, optional: return (samples, samplingRate) to play.

    Parameters (default), (type):
    ------------------------------

        * show (True), (bool):
            open the window. False builds the figure without showing
            it, for scripts and tests;

        * values:
            starting value of any control, by its name.
    """

    title = ''
    sliders = ()
    choices = ()
    figureSize = (10, 6.5)

    def __init__(self, show=True, **values):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons, Slider

        self.values = {}
        self.theme = get_theme()
        self._limits, self._options = {}, {}
        for name, _, low, high, start, _ in self.sliders:
            self.values[name] = float(start)
            self._limits[name] = (low, high)
        for name, _, options in self.choices:
            self.values[name] = options[0]
            self._options[name] = tuple(options)
        for name, value in values.items():
            self._store(name, value)

        self.figure = plt.figure(figsize=self.figureSize)
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title(
                translate(self.title))
        numSliders = max(len(self.sliders), 1)
        hasSide = bool(self.choices) or self._has_sound()
        outer = self.figure.add_gridspec(
            2, 2 if hasSide else 1,
            height_ratios=(1, 0.055 * numSliders + 0.02),
            width_ratios=(1, 0.2) if hasSide else (1,),
            left=0.08, right=0.97, top=0.93, bottom=0.04, hspace=0.22,
            wspace=0.08)
        self.figure.suptitle(translate(self.title), fontsize=11)
        self.build(outer[0, 0])

        self._sliderWidgets, self._choiceWidgets = {}, {}
        if self.sliders:
            # The first column leaves room for the labels of the sliders.
            rows = outer[1, 0].subgridspec(len(self.sliders), 2, hspace=0.6,
                                           width_ratios=(0.3, 1))
            for row, (name, label, low, high, _, step) in enumerate(
                    self.sliders):
                axes = self.figure.add_subplot(rows[row, 1])
                slider = Slider(axes, translate(label), low, high,
                                valinit=self.values[name], valstep=step)
                slider.on_changed(lambda value, name=name:
                                  self._changed(name, value))
                self._sliderWidgets[name] = slider
        if hasSide:
            count = len(self.choices) + (1 if self._has_sound() else 0)
            side = outer[0, 1].subgridspec(
                count, 1, hspace=0.25,
                height_ratios=[max(len(options), 2) for _, _, options
                               in self.choices]
                + ([1] if self._has_sound() else []))
            for row, (name, label, options) in enumerate(self.choices):
                axes = self.figure.add_subplot(side[row])
                axes.set_title(translate(label), fontsize=9)
                # The buttons show the options in the language set, and
                # give back the option itself.
                shown = [translate(option) for option in options]
                radio = RadioButtons(axes, shown,
                                     active=options.index(
                                         self.values[name]))
                radio.on_clicked(
                    lambda value, name=name, shown=shown, options=options:
                    self._changed(name, options[shown.index(value)]))
                self._choiceWidgets[name] = radio
            if self._has_sound():
                self._playButton = Button(
                    self.figure.add_subplot(side[count - 1]),
                    translate('Play'))
                self._playButton.on_clicked(lambda event: self.play())
        self.draw()
        self._translate_plots()
        self._apply_theme()
        if show:
            plt.show(block=False)

    # To be written by the subclass ---------------------------------------

    def build(self, area):
        raise NotImplementedError

    def draw(self):
        raise NotImplementedError

    # Controls ------------------------------------------------------------

    def _has_sound(self):
        return type(self).sound is not Demo.sound

    def sound(self):
        """(samples, samplingRate) of what `play` plays, when the
        demonstration has a sound."""
        raise NotImplementedError

    def _store(self, name, value):
        if name in self._limits:
            low, high = self._limits[name]
            if not low <= value <= high:
                raise ValueError("'%s' goes from %g to %g." % (name, low,
                                                                high))
            self.values[name] = float(value)
        elif name in self._options:
            if value not in self._options[name]:
                raise ValueError("'%s' is one of %s."
                                 % (name, self._options[name]))
            self.values[name] = value
        else:
            raise ValueError("The controls are %s."
                             % sorted(list(self._limits)
                                      + list(self._options)))

    def _translate_plots(self):
        # Axis labels, legends and text ticks in the language set. It
        # runs after every drawing, because a demonstration may write
        # them again.
        for axes in self.figure.axes:
            axes.set_xlabel(translate(axes.get_xlabel()))
            axes.set_ylabel(translate(axes.get_ylabel()))
            legend = axes.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_text(translate(text.get_text()))
            for axis in (axes.xaxis, axes.yaxis):
                labels = [tick.get_text() for tick in axis.get_ticklabels()]
                shown = [translate(label) for label in labels]
                if shown != labels:
                    axis.set_ticks(axis.get_ticklocs())
                    axis.set_ticklabels(shown)

    def _apply_theme(self):
        # The dark look, put on after every drawing, because clearing
        # the axes brings the colours of matplotlib back.
        if self.theme != 'dark':
            return
        self.figure.set_facecolor(DARK['background'])
        for text in self.figure.texts:
            text.set_color(DARK['text'])
        for axes in self.figure.axes:
            axes.set_facecolor(DARK['axes'])
            for spine in axes.spines.values():
                spine.set_color(DARK['grid'])
            axes.tick_params(colors=DARK['faint'], which='both')
            axes.xaxis.label.set_color(DARK['text'])
            axes.yaxis.label.set_color(DARK['text'])
            axes.title.set_color(DARK['text'])
            for text in axes.texts:
                text.set_color(DARK['text'])
            # What was drawn in black or dark grey would not be seen.
            for line in axes.lines:
                if _is_dark_grey(line.get_color()):
                    line.set_color(DARK['text'])
                if _is_dark_grey(line.get_markerfacecolor()):
                    line.set_markerfacecolor(DARK['text'])
                    line.set_markeredgecolor(DARK['text'])
            for collection in axes.collections:
                colours = collection.get_edgecolor()
                if len(colours) == 1 and _is_dark_grey(colours[0][:3]):
                    collection.set_edgecolor(DARK['text'])
            legend = axes.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(DARK['background'])
                legend.get_frame().set_edgecolor(DARK['grid'])
                for text in legend.get_texts():
                    text.set_color(DARK['text'])
                for handle in legend.get_lines():
                    if _is_dark_grey(handle.get_color()):
                        handle.set_color(DARK['text'])
        for slider in self._sliderWidgets.values():
            slider.label.set_color(DARK['text'])
            slider.valtext.set_color(DARK['text'])
            slider.poly.set_facecolor(DARK['accent'])
            slider.track.set_facecolor(DARK['grid'])
        for radio in self._choiceWidgets.values():
            for label in radio.labels:
                label.set_color(DARK['text'])
        if self._has_sound():
            self._playButton.color = DARK['axes']
            self._playButton.hovercolor = DARK['grid']
            self._playButton.ax.set_facecolor(DARK['axes'])
            self._playButton.label.set_color(DARK['text'])

    def _changed(self, name, value):
        self._store(name, value)
        self.draw()
        self._translate_plots()
        self._apply_theme()
        self.figure.canvas.draw_idle()

    def set(self, name=None, value=None, **values):
        """
        Change one control, `set('frequency', 440)`, or several,
        `set(frequency=440, bits=8)`, and redraw. The widgets follow.
        """
        if name is not None:
            values[name] = value
        for key, new in values.items():
            self._store(key, new)
            if key in self._sliderWidgets:
                widget = self._sliderWidgets[key]
                widget.eventson = False
                widget.set_val(self.values[key])
                widget.eventson = True
            elif key in self._choiceWidgets:
                widget = self._choiceWidgets[key]
                widget.eventson = False
                widget.set_active(self._options[key].index(new))
                widget.eventson = True
        self.draw()
        self._translate_plots()
        self._apply_theme()
        self.figure.canvas.draw_idle()

    def play(self):
        """Play the sound of the demonstration on the default output
        device, scaled so that it does not clip."""
        import sounddevice
        samples, samplingRate = self.sound()
        samples = np.asarray(samples, dtype=float)
        peak = np.max(np.abs(samples)) if samples.size else 0.
        sounddevice.play(samples / max(peak, 1.), int(samplingRate))

    def close(self):
        """Close the window."""
        import matplotlib.pyplot as plt
        plt.close(self.figure)
