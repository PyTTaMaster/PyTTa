# -*- coding: utf-8 -*-
"""
Render a picture of every interactive window of PyTTa, for the gallery
of the documentation.

    python docs/make_screens.py

It builds each window without showing it, with its starting values, and
saves it to docs/pyttadoc/_static/screens. The tools of the menu of
`pytta.apps.studio` are drawn in the dark look of the menu and the
classroom demonstrations of `pytta.edu` in the light one. It then
writes docs/pyttadoc/gallery.rst. The pictures are drawings of the
windows as matplotlib renders them, without the frame that the
operating system puts around a window.
"""

import io
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
FOLDER = os.path.join(HERE, 'pyttadoc', '_static', 'screens')


def save(figure, name, dpi=62):
    """Save a figure as a small PNG with a reduced palette."""
    from PIL import Image
    buffer = io.BytesIO()
    figure.savefig(buffer, dpi=dpi, facecolor=figure.get_facecolor())
    buffer.seek(0)
    picture = Image.open(buffer).convert('RGB').quantize(96)
    picture.save(os.path.join(FOLDER, name + '.png'), optimize=True)
    return name


def vowel(samplingRate=16000):
    """A sung vowel with a little vibrato, for the voice editor."""
    time = np.arange(int(1.2 * samplingRate)) / samplingRate
    pitch = 140. * (1 + 0.02 * np.sin(2 * np.pi * 5 * time))
    phase = np.cumsum(pitch) / samplingRate
    pulses = (np.diff(np.floor(phase), prepend=0.) > 0).astype(float)
    voice = pulses
    for formant, width in ((700., 90.), (1200., 110.), (2600., 160.)):
        radius = np.exp(-np.pi * width / samplingRate)
        voice = ss.lfilter([1.], [1., -2 * radius * np.cos(
            2 * np.pi * formant / samplingRate), radius**2], voice)
    voice *= np.hanning(voice.size)**0.25
    return voice / np.max(np.abs(voice)), samplingRate


def main():
    import matplotlib.pyplot as plt
    from pytta.apps import analyzer, studio, voicelab
    from pytta.edu import menu

    os.makedirs(FOLDER, exist_ok=True)
    sections = []

    names = [save(studio.Studio(show=False).figure, 'apps_studio', 80)]
    sections.append(('The menu', names))
    plt.close('all')

    tools = []
    for tool in studio.catalogue():
        if tool['subject'] == 'Teaching':
            continue
        window = studio.open_tool(tool['name'], show=False)
        if isinstance(window, analyzer.Analyzer):
            window.simulated = True
            for _ in range(60):
                window.update(window.simulated_block(), redraw=False)
            window._set_title()
            window._draw()
        module = tool['module'].replace('pytta.', '').replace('.', '_')
        tools.append(save(window.figure, '%s_%s' % (module, tool['class'])))
        plt.close('all')
    sections.append(('Tools of the menu', tools))

    editor = voicelab.VoiceEditor(*vowel(), show=False)
    sections.append(('Voice editor', [save(editor.figure, 'apps_voicelab')]))
    plt.close('all')

    demos = [save(menu.Launcher(show=False).figure, 'edu_menu')]
    plt.close('all')
    for entry in menu.catalogue():
        window = entry['class'](show=False)
        demos.append(save(window.figure,
                          'edu_' + entry['name'].replace('.', '_')))
        plt.close('all')
    sections.append(('Classroom demonstrations', demos))

    lines = ['Gallery', '=======', '',
             'A picture of every interactive window, as it opens. They are',
             'drawn by ``docs/make_screens.py``.', '']
    for title, pictures in sections:
        lines += [title, '-' * len(title), '']
        for name in pictures:
            lines += ['.. image:: _static/screens/%s.png' % name,
                      '   :width: 620', '   :alt: %s' % name, '']
    with open(os.path.join(HERE, 'pyttadoc', 'gallery.rst'), 'w') as file:
        file.write('\n'.join(lines))
    return sum(len(pictures) for _, pictures in sections)


if __name__ == '__main__':
    print('%d pictures' % main())
