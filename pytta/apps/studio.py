# -*- coding: utf-8 -*-
"""
PyTTa Studio: one window with a menu of the interactive tools of PyTTa.

Each tool of the menu is a window of its own, with plots and controls,
that also works without the menu and can be driven from a script. The
menu is built from `TOOLS`, a list with the subject, the name shown, the
module and the class of each window, so a new tool enters the menu with
one line.

    >>> import pytta
    >>> studio = pytta.apps.studio.Studio()
    >>> window = studio.open('Transforms')

From the shell:

    python -m pytta.apps.studio            # the menu
    python -m pytta.apps.studio --list     # the tools, as text
    python -m pytta.apps.studio Transforms # one tool

Available:

    >>> pytta.apps.studio.TOOLS
    >>> pytta.apps.studio.catalogue()
    >>> pytta.apps.studio.open_tool(name)
    >>> pytta.apps.studio.Studio()
"""

import importlib
import sys


__all__ = ['TOOLS', 'catalogue', 'open_tool', 'Studio', 'main']

#: (subject, name shown, module, class, one line about it).
TOOLS = (
    ('Processing', 'Transforms', 'pytta.transforms', 'TransformsPanel',
     'Walsh-Hadamard, cepstrum, Hilbert envelope and wavelets on test signals'),
    ('Processing', 'Adaptive filters', 'pytta.adaptive', 'AdaptivePanel',
     'An adaptive filter learning an unknown system: LMS, NLMS and RLS'),
    ('Processing', 'Audio features', 'pytta.features', 'FeaturesPanel',
     'Mel spectrogram, MFCC and onsets of a short melody'),
    ('Processing', 'Crossover', 'pytta.crossover', 'CrossoverPanel',
     'Butterworth and Linkwitz-Riley crossovers, with the sum of the two drivers'),
    ('Measurement', 'Source localization', 'pytta.localization', 'ArrayPanel',
     'Direction of a source with a microphone array: delay-and-sum map'),
    ('Measurement', 'Modal analysis', 'pytta.modal', 'ModalPanel',
     'Natural frequencies, damping and mode shapes of a beam from its FRFs'),
    ('Measurement', 'Rotating machinery', 'pytta.machinery', 'MachineryPanel',
     'Order tracking, Campbell diagram and envelope analysis of a bearing'),
    ('Measurement', 'Real-time analyzer', 'pytta.apps.analyzer', 'Analyzer',
     'Spectrum, one-third octaves, spectrogram and level of the sound card input, live'),
    ('Measurement', 'Session', 'pytta.session', 'SessionPanel',
     'The positions and results of a measurement session, seen from above'),
    ('Hearing', 'Audiometry', 'pytta.audiometry', 'AudiometryPanel',
     'The ascending method of ISO 8253-1 with a simulated listener, and the audiogram'),
    ('Hearing', 'Speech in noise', 'pytta.speechtest', 'SpeechTestPanel',
     'The adaptive procedure for the speech reception threshold, with a simulated listener'),
    ('Hearing', 'Adaptive procedures', 'pytta.psychophysics', 'ProcedurePanel',
     'Staircases, stochastic approximation and Bayesian procedures, compared on a simulated listener'),
    ('Hearing', 'Binaural cues', 'pytta.binaural', 'BinauralPanel',
     'Time and level differences between the ears for a source around a spherical head'),
    ('Rooms', 'Stage support', 'pytta.stage', 'StagePanel',
     'Early and late support on a stage, with a shell and the reverberation of the hall'),
    ('Rooms', 'Diffuser', 'pytta.diffusion', 'DiffuserPanel',
     'Polar response and diffusion coefficient of a quadratic residue diffuser'),
    ('Rooms', 'Microperforated panel', 'pytta.mpp', 'MPPPanel',
     'Absorption of a microperforated panel in front of a cavity'),
    ('Rooms', 'Flow resistivity fit', 'pytta.porousfit', 'PorousFitPanel',
     'Flow resistivity of a porous layer from its measured absorption'),
    ('Environment', 'Noise monitoring', 'pytta.monitoring', 'MonitoringPanel',
     'A day at a monitoring station: period levels, L den, statistical levels and events'),
    ('Simulation', 'Waves (FDTD)', 'pytta.fdtd', 'FDTDPanel',
     'A pulse in a room by finite differences: reflection, diffraction, modes'),
    ('Simulation', 'Multilayer wall', 'pytta.multilayer', 'WallPanel',
     'Sound reduction index of a wall of plates, air gaps and porous fills'),
    ('Simulation', 'Energy analysis (SEA)', 'pytta.sea', 'SEAPanel',
     'Two rooms and a wall as three subsystems, with the paths of the sound'),
    ('Simulation', 'Noise map', 'pytta.noisemap', 'NoiseMapPanel',
     'A-weighted level over a site with two sources and a barrier (ISO 9613-2)'),
    ('Simulation', 'Finite elements', 'pytta.fem2d', 'FEMPanel',
     'Modes and sound field of a room of any shape, by finite elements'),
    ('Simulation', 'Element types', 'pytta.elements', 'ElementsPanel',
     'Triangles and quadrilaterals, linear and quadratic, compared on the modes of a room'),
    ('Simulation', 'Element types 3D', 'pytta.elements', 'SolidElementsPanel',
     'Tetrahedra, hexahedra and prisms compared on the modes of a room'),
    ('Simulation', 'Mesh a room', 'pytta.meshing', 'MeshPanel',
     'Draw the plan of a room with the mouse, mesh it and see its modes'),
    ('Teaching', 'Demonstrations', 'pytta.edu.menu', 'Launcher',
     'The menu of the classroom demonstrations of pytta.edu'),
)

#: Colours of the menu: background, card, text, faint text, and one
#: accent for each subject.
THEME = {'background': '#12161c', 'card': '#1c232d', 'hover': '#2a3442',
         'text': '#e8edf2', 'faint': '#8794a3'}
ACCENTS = ('#4fb3ff', '#ffb454', '#7ee787', '#ff7b9c', '#c297ff', '#5eead4')


def catalogue():
    """
    The tools of the menu.

    Return (type):
    --------------

        * tools (list of dict):
            'subject', 'name', 'module', 'class' and 'about' of each
            tool, in the order of the menu.
    """
    return [dict(zip(('subject', 'name', 'module', 'class', 'about'), tool))
            for tool in TOOLS]


def open_tool(name, show=True, theme='dark', **values):
    """
    Open a tool by its name in the menu, or by the name of its class.

    Parameters (default), (type):
    ------------------------------

        * name (), (str):
            e.g. 'Transforms' or 'TransformsPanel';

        * show (True), (bool):
            False builds the window without showing it;

        * theme ('dark'), (str):
            'dark', the look of the menu, or 'light', the plain look of
            matplotlib;

        * values:
            starting values of its controls.

    Return (type):
    --------------

        * window:
            the window of the tool.
    """
    from pytta.edu._demo import set_theme
    for tool in catalogue():
        if name in (tool['name'], tool['class']):
            module = importlib.import_module(tool['module'])
            previous = set_theme(theme)
            try:
                return getattr(module, tool['class'])(show=show, **values)
            finally:
                set_theme(previous)
    raise ValueError("No tool is called '%s'. The tools are %s."
                     % (name, [tool['name'] for tool in catalogue()]))


class Studio(object):
    """
    The menu window: a column for each subject and a button for each
    tool. A click opens the tool and keeps the menu open.

    Parameters (default), (type):
    ------------------------------

        * show (True), (bool):
            open the window. False builds it without showing it.

    Attributes:
    -----------

        * figure: the matplotlib figure;
        * buttons: the buttons, by the name of the tool;
        * windows: the windows opened from the menu, in order.
    """

    def __init__(self, show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        tools = catalogue()
        subjects = []
        for tool in tools:
            if tool['subject'] not in subjects:
                subjects.append(tool['subject'])
        rows = max(sum(tool['subject'] == subject for tool in tools)
                   for subject in subjects)
        self.figure = plt.figure(
            figsize=(max(2.3 * len(subjects), 6.4), 2.2 + 0.62 * rows),
            facecolor=THEME['background'])
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title('PyTTa Studio')
        height = self.figure.get_figheight()
        top = 1 - 1.25 / height
        self.figure.text(0.04, 1 - 0.50 / height, 'PyTTa Studio',
                         color=THEME['text'], fontsize=22,
                         fontweight='bold', va='center')
        self.figure.text(0.04, 1 - 0.92 / height,
                         'Interactive tools for acoustics and vibration',
                         color=THEME['faint'], fontsize=10.5, va='center')
        self._status = self.figure.text(
            0.04, 0.28 / height, 'Point at a tool to see what it does.',
            color=THEME['faint'], fontsize=9.5, va='center')
        grid = self.figure.add_gridspec(
            rows + 1, len(subjects), left=0.04, right=0.96, top=top,
            bottom=0.62 / height, hspace=0.32, wspace=0.10,
            height_ratios=[0.55] + [1] * rows)
        self.buttons, self.windows, self._about = {}, [], {}
        for column, subject in enumerate(subjects):
            accent = ACCENTS[column % len(ACCENTS)]
            header = self.figure.add_subplot(grid[0, column])
            header.set_facecolor(THEME['background'])
            header.set_xticks([])
            header.set_yticks([])
            for side, spine in header.spines.items():
                spine.set_visible(side == 'bottom')
                spine.set_color(accent)
                spine.set_linewidth(2.2)
            header.text(0., 0.45, subject.upper(), color=accent, fontsize=9,
                        fontweight='bold', va='center',
                        transform=header.transAxes)
            mine = [tool for tool in tools if tool['subject'] == subject]
            for row, tool in enumerate(mine):
                axes = self.figure.add_subplot(grid[row + 1, column])
                button = Button(axes, tool['name'], color=THEME['card'],
                                hovercolor=THEME['hover'])
                button.label.set_color(THEME['text'])
                button.label.set_fontsize(10)
                for spine in axes.spines.values():
                    spine.set_color(THEME['hover'])
                button.on_clicked(lambda event, name=tool['name']:
                                  self.open(name))
                self.buttons[tool['name']] = button
                self._about[axes] = tool['about']
        self.figure.canvas.mpl_connect('motion_notify_event', self._hover)
        if show:
            plt.show(block=False)

    def _hover(self, event):
        about = self._about.get(event.inaxes)
        if about is not None and self._status.get_text() != about:
            self._status.set_text(about)
            self.figure.canvas.draw_idle()

    def open(self, name, show=True):
        """Open a tool of the menu and return its window."""
        window = open_tool(name, show=show)
        self.windows.append(window)
        return window

    def close(self):
        """Close the menu. The tools opened from it stay open."""
        import matplotlib.pyplot as plt
        plt.close(self.figure)


def main(arguments=None):
    """Entry point of `python -m pytta.apps.studio`."""
    import matplotlib.pyplot as plt
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments[:1] == ['--list']:
        subject = None
        for tool in catalogue():
            if tool['subject'] != subject:
                subject = tool['subject']
                print(subject)
            print('    %-22s %s' % (tool['name'], tool['about']))
        return 0
    try:
        window = open_tool(arguments[0]) if arguments else Studio()
    except ValueError as error:
        print(error)
        return 2
    plt.show()
    return 0 if window is not None else 1


if __name__ == '__main__':
    sys.exit(main())
