# -*- coding: utf-8 -*-
"""
Menu of the demonstrations of pytta.edu.

From a terminal:

    python -m pytta.edu                  open the menu window
    python -m pytta.edu --list           list the demonstrations
    python -m pytta.edu waves.BeatsDemo  open one of them
    python -m pytta.edu --lang pt        the same, in Portuguese

From Python:

    >>> pytta.edu.menu.catalogue()
    >>> pytta.edu.menu.open_demo('waves.BeatsDemo')
    >>> pytta.edu.menu.Launcher()

The catalogue is built by looking for the windows in the modules of
pytta.edu, so a new demonstration is in the menu as soon as it exists.
"""

import importlib
import inspect

from ._demo import Demo
from ._language import set_language, translate


__all__ = ['SUBJECTS', 'catalogue', 'open_demo', 'Launcher', 'main']

#: Subject of the course that each module serves, in the order of the
#: menu.
SUBJECTS = (('Signals', ('signals',)),
            ('Waves', ('waves',)),
            ('Psychoacoustics', ('listening',)),
            ('Room acoustics', ('roomdesign', 'auralization')),
            ('Noise control', ('insulation', 'mufflers', 'vibration')),
            ('Electroacoustics', ('analogies', 'transducers', 'boxes',
                                  'arrays')),
            ('Audio and music', ('synthesis', 'tuning')))

_SUBJECTS_PT = {'Signals': 'Sinais', 'Waves': 'Ondas',
                'Psychoacoustics': 'Psicoacústica',
                'Room acoustics': 'Acústica de salas',
                'Noise control': 'Controle de ruído',
                'Electroacoustics': 'Eletroacústica',
                'Audio and music': 'Áudio e música'}


def catalogue():
    """
    The demonstration windows of pytta.edu.

    Return (type):
    --------------

        * entries (list of dict):
            one for each window, in the order of the menu, with
            'subject', 'name' (module.Class, as `open_demo` takes it),
            'title' (in English) and 'class'.
    """
    entries = []
    for subject, modules in SUBJECTS:
        for moduleName in modules:
            module = importlib.import_module('pytta.edu.' + moduleName)
            for className, cls in inspect.getmembers(module,
                                                     inspect.isclass):
                if issubclass(cls, Demo) and cls is not Demo \
                        and cls.__module__ == module.__name__:
                    entries.append({'subject': subject,
                                    'name': '%s.%s' % (moduleName,
                                                       className),
                                    'title': cls.title, 'class': cls})
    return entries


def open_demo(name, show=True, **values):
    """
    Open a demonstration by its name in the catalogue.

    Parameters (default), (type):
    ------------------------------

        * name (), (str):
            'module.Class', e.g. 'waves.BeatsDemo'. The class name
            alone is enough when no other window has it;

        * show (True), (bool):
            open the window. False builds it without showing;

        * values:
            starting values of its controls.

    Return (type):
    --------------

        * demo:
            the demonstration.
    """
    entries = catalogue()
    matches = [entry for entry in entries
               if name in (entry['name'], entry['name'].split('.')[1])]
    if len(matches) != 1:
        raise ValueError("No demonstration is called %r. The names are: %s"
                         % (name, ', '.join(entry['name']
                                            for entry in entries)))
    return matches[0]['class'](show=show, **values)


class Launcher(object):
    """
    Window with a button for each demonstration, by subject.

    Parameters (default), (type):
    ------------------------------

        * show (True), (bool):
            open the window. False builds it without showing, and then
            `open` builds the demonstrations without showing them too.

    Attributes:
    ------------

        * opened: the demonstrations opened from this menu.
    """

    def __init__(self, show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self._show = bool(show)
        self.opened = []
        entries = catalogue()
        subjects = [subject for subject, _ in SUBJECTS]
        most = max(sum(entry['subject'] == subject for entry in entries)
                   for subject in subjects)
        self.figure = plt.figure(figsize=(2.6 * len(subjects),
                                          0.6 * most + 1.2))
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title('pytta.edu')
        grid = self.figure.add_gridspec(most + 1, len(subjects), left=0.01,
                                        right=0.99, top=0.98, bottom=0.02,
                                        hspace=0.25, wspace=0.06)
        self._buttons = {}
        for column, subject in enumerate(subjects):
            heading = self.figure.add_subplot(grid[0, column])
            heading.set_axis_off()
            shown = _SUBJECTS_PT.get(subject, subject) \
                if translate('Play') != 'Play' else subject
            heading.text(0.5, 0.3, shown, ha='center', weight='bold',
                         fontsize=10)
            row = 1
            for entry in entries:
                if entry['subject'] != subject:
                    continue
                button = Button(self.figure.add_subplot(grid[row, column]),
                                translate(entry['title']))
                button.label.set_fontsize(7.5)
                button.on_clicked(lambda event, name=entry['name']:
                                  self.open(name))
                self._buttons[entry['name']] = button
                row += 1
        if show:
            plt.show(block=False)

    def open(self, name):
        """Open the demonstration of that name and return it."""
        demo = open_demo(name, show=self._show)
        self.opened.append(demo)
        return demo


def main(arguments=None):
    """
    Entry of `python -m pytta.edu`. Returns the text that was printed,
    or the window that was opened.
    """
    import argparse
    parser = argparse.ArgumentParser(
        prog='python -m pytta.edu',
        description='Interactive demonstrations for courses of acoustics.')
    parser.add_argument('name', nargs='?',
                        help="a demonstration, e.g. waves.BeatsDemo")
    parser.add_argument('--list', action='store_true',
                        help='list the demonstrations and leave')
    parser.add_argument('--lang', default='en', choices=('en', 'pt'),
                        help='language of the controls')
    parser.add_argument('--no-show', action='store_true',
                        help='build the window without showing it')
    options = parser.parse_args(arguments)
    set_language(options.lang)
    if options.list:
        lines, subject = [], None
        for entry in catalogue():
            if entry['subject'] != subject:
                subject = entry['subject']
                lines.append(_SUBJECTS_PT.get(subject, subject)
                             if options.lang == 'pt' else subject)
            lines.append('    %-36s %s' % (entry['name'],
                                           translate(entry['title'])))
        text = '\n'.join(lines)
        print(text)
        return text
    show = not options.no_show
    window = open_demo(options.name, show=False) if options.name \
        else Launcher(show=False)
    if show:
        import matplotlib.pyplot as plt
        # A menu built without showing opens its demonstrations hidden:
        # here they are to be seen.
        if isinstance(window, Launcher):
            window._show = True
        plt.show()
    return window
