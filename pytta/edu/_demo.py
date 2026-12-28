# -*- coding: utf-8 -*-
"""
Base of the interactive demonstrations of pytta.edu.

A demonstration is a matplotlib window with plots, a slider for each
number that the student can change, a set of buttons for each choice, and
a button to listen to the result when there is a sound. Everything the
window does is also a method (`set`, `play`, `sound`), so a demonstration
can be driven from a notebook or a script, and tested without a display.
"""

import csv
import json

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

    Every window has four small buttons at its top left corner, which
    write to the folder from which Python was started, in files named
    after the window:

        * Export: the curves on the screen as a table (.csv), with the
          values of the controls at its top, and the picture (.png);
        * Code: the Python lines that open the window as it is (.py),
          to take the calculation to a script;
        * Store and Recall: the values of the controls, kept in a small
          file (.json) and brought back.

    The same from a script, with any file name: `export`, `code`,
    `save_settings`, `load_settings` and `data`.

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
        self._toolButtons = {}
        for column, (name, action) in enumerate((
                ('Export', self._export_clicked),
                ('Code', self._code_clicked),
                ('Store', self._store_clicked),
                ('Recall', self._recall_clicked))):
            button = Button(self.figure.add_axes(
                [0.008 + 0.062 * column, 0.957, 0.056, 0.033]), name)
            button.label.set_fontsize(8)
            button.on_clicked(lambda event, action=action: action())
            self._toolButtons[name] = button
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
        buttons = list(self._toolButtons.values())
        if self._has_sound():
            buttons.append(self._playButton)
        for button in buttons:
            button.color = DARK['axes']
            button.hovercolor = DARK['grid']
            button.ax.set_facecolor(DARK['axes'])
            button.label.set_color(DARK['text'])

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

    # Taking the work out of the window ----------------------------------

    def _plot_axes(self):
        # The axes of the plots, without those of the controls.
        controls = [widget.ax for widget in self._sliderWidgets.values()] \
            + [widget.ax for widget in self._choiceWidgets.values()] \
            + [button.ax for button in self._toolButtons.values()]
        if self._has_sound():
            controls.append(self._playButton.ax)
        return [axes for axes in self.figure.axes if axes not in controls]

    def data(self):
        """
        The curves on the screen.

        Return (type):
        --------------

            * curves (list of dict):
                for each curve of each plot, 'name' (its legend, or a
                number), 'x label' and 'y label' (those of its plot),
                and its 'x' and 'y' values. Lines of two points or
                fewer, which mark a value, are left out, and so are
                maps and bars: for those, and for results that are not
                drawn, read the attributes of the window, which
                `code()` lists.
        """
        curves = []
        for axes in self._plot_axes():
            for line in axes.lines:
                try:
                    x = np.asarray(line.get_xdata(), dtype=float)
                    y = np.asarray(line.get_ydata(), dtype=float)
                except (TypeError, ValueError):
                    continue
                if x.ndim != 1 or x.size <= 2 or x.size != y.size:
                    continue
                label = line.get_label()
                if not label or label.startswith('_'):
                    label = 'curve %d' % (len(curves) + 1)
                curves.append({'name': label, 'x label': axes.get_xlabel(),
                               'y label': axes.get_ylabel(), 'x': x, 'y': y})
        return curves

    def export(self, fileName):
        """
        Write the curves on the screen as a table.

        Parameters (default), (type):
        ------------------------------

            * fileName (), (str):
                a .csv file: lines starting with '#' with the title,
                the class and the value of each control, then two
                columns for each curve, its x and its y, with their
                names in the first row. Curves of different lengths
                leave empty cells;

        Return (type):
        --------------

            * numCurves (int):
                number of curves written.
        """
        curves = self.data()
        with open(fileName, 'w', newline='', encoding='utf-8') as file:
            file.write('# %s\n# %s.%s\n' % (self.title, type(self).__module__,
                                           type(self).__name__))
            for name, value in self.values.items():
                file.write('# %s = %s\n' % (name, value))
            writer = csv.writer(file)
            header = []
            for curve in curves:
                header += ['%s | %s' % (curve['x label'] or 'x',
                                        curve['name']),
                           '%s | %s' % (curve['y label'] or 'y',
                                        curve['name'])]
            writer.writerow(header)
            longest = max([curve['x'].size for curve in curves] or [0])
            for row in range(longest):
                cells = []
                for curve in curves:
                    inside = row < curve['x'].size
                    cells += [repr(float(curve['x'][row])) if inside else '',
                              repr(float(curve['y'][row])) if inside else '']
                writer.writerow(cells)
        return len(curves)

    def results(self):
        """
        Names of the results that the window keeps as attributes after
        each drawing, such as a level or a list of frequencies: numbers,
        arrays, and lists and dicts of them.
        """
        def plain(value, depth=0):
            if isinstance(value, (bool, int, float, complex, str,
                                  np.number, np.ndarray)):
                return True
            if depth < 2 and isinstance(value, (list, tuple)):
                return all(plain(item, depth + 1) for item in value[:20])
            if depth < 2 and isinstance(value, dict):
                return all(plain(item, depth + 1)
                           for item in list(value.values())[:20])
            return False
        skipped = ('values', 'theme', 'title')
        return sorted(name for name, value in vars(self).items()
                      if not name.startswith('_') and name not in skipped
                      and plain(value))

    def code(self):
        """
        Python lines that open this window as it is now, and that name
        the results it keeps. With `show=False` in place of `show=True`
        the same lines compute without a window.
        """
        cls = type(self)
        arguments = ''.join(',\n    %s=%r' % (name, value)
                            for name, value in self.values.items())
        lines = ['from %s import %s' % (cls.__module__, cls.__name__), '',
                 'window = %s(\n    show=True%s)' % (cls.__name__, arguments),
                 '']
        names = self.results()
        if names:
            lines.append('# Results kept by the window:')
            lines += ['# window.%s' % name for name in names]
        lines += ['# The curves on the screen: window.data()',
                  '# As a table: window.export(\'%s.csv\')' % cls.__name__,
                  '']
        return '\n'.join(lines)

    def save_settings(self, fileName):
        """Write the values of the controls to a .json file."""
        with open(fileName, 'w', encoding='utf-8') as file:
            json.dump({'class': '%s.%s' % (type(self).__module__,
                                           type(self).__name__),
                       'values': self.values}, file, indent=2)

    def load_settings(self, fileName):
        """Set the controls to the values of a file written by
        `save_settings` from a window of the same kind."""
        with open(fileName, encoding='utf-8') as file:
            content = json.load(file)
        mine = '%s.%s' % (type(self).__module__, type(self).__name__)
        if content.get('class') != mine:
            raise ValueError("The file holds the settings of %s, not of %s."
                             % (content.get('class'), mine))
        self.set(**content['values'])

    def _say(self, message):
        # A word about what a button did, next to the title.
        self.figure.suptitle('%s   (%s)' % (translate(self.title), message),
                             fontsize=11)
        self.message = message
        self._apply_theme()
        self.figure.canvas.draw_idle()

    def _attempt(self, action, done):
        try:
            action()
            self._say(done)
        except Exception as error:
            self._say('%s: %s' % (type(error).__name__, error))

    def _export_clicked(self):
        name = type(self).__name__

        def action():
            self.export(name + '.csv')
            self.figure.savefig(name + '.png',
                                facecolor=self.figure.get_facecolor())
        self._attempt(action, 'exported %s.csv and %s.png' % (name, name))

    def _code_clicked(self):
        name = type(self).__name__ + '_code.py'

        def action():
            with open(name, 'w', encoding='utf-8') as file:
                file.write(self.code())
            print(self.code())
        self._attempt(action, 'code written to %s' % name)

    def _store_clicked(self):
        name = type(self).__name__ + '.json'
        self._attempt(lambda: self.save_settings(name),
                      'settings stored in %s' % name)

    def _recall_clicked(self):
        name = type(self).__name__ + '.json'
        self._attempt(lambda: self.load_settings(name),
                      'settings recalled from %s' % name)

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
