# -*- coding: utf-8 -*-
"""
The demonstrations of pytta.edu inside a Jupyter notebook.

In a notebook a matplotlib figure is a picture, and the sliders drawn in
it do not move. `interact` puts the controls of the notebook itself under
the picture, a slider for each number and a menu for each choice, and
draws the picture again when one of them changes. The sound is played by
the browser, so it also works when the notebook runs on another machine:

    >>> from pytta.edu import waves, notebook
    >>> notebook.interact(waves.StandingWaveDemo)

It needs ipywidgets, which is imported when the function is called, so
PyTTa does not depend on it. `show` uses it when it is installed and
falls back to the plain picture when it is not, which makes a notebook
run everywhere.

Available functions:

    >>> pytta.edu.notebook.interact(demo)
    >>> pytta.edu.notebook.show(demo)
    >>> pytta.edu.notebook.audio(demo)
"""

import numpy as np

from ._demo import Demo
from ._language import translate


__all__ = ['interact', 'show', 'audio']


def _instance(demo, values):
    if isinstance(demo, type) and issubclass(demo, Demo):
        return demo(show=False, **values)
    if isinstance(demo, Demo):
        if values:
            demo.set(**values)
        return demo
    raise TypeError("'demo' is a demonstration of pytta.edu, or its class.")


def audio(demo):
    """
    The sound of a demonstration as an audio player of the notebook,
    scaled so that it does not clip.
    """
    from IPython.display import Audio
    samples, samplingRate = demo.sound()
    samples = np.asarray(samples, dtype=float)
    peak = np.max(np.abs(samples)) if samples.size else 0.
    samples = samples / max(peak, 1.)
    # A stereo sound goes as (channels, samples).
    return Audio(samples.T if samples.ndim == 2 else samples,
                 rate=int(samplingRate), normalize=False)


def interact(demo, **values):
    """
    Show a demonstration in a notebook with the controls of the notebook
    under it.

    Parameters (default), (type):
    ------------------------------

        * demo (), (Demo | class):
            a demonstration, or its class, e.g.
            `pytta.edu.waves.BeatsDemo`;

        * values:
            starting values of its controls.

    Return (type):
    --------------

        * box (ipywidgets.VBox):
            the picture, the controls and, when the demonstration has a
            sound, a button that plays it. The demonstration is its
            attribute `demo`, and the controls are in `controls`, by
            name.
    """
    try:
        import ipywidgets as widgets
    except ImportError as error:
        raise ImportError("pytta.edu.notebook.interact needs ipywidgets, "
                          "which is installed with 'pip install "
                          "ipywidgets'.") from error
    from IPython.display import display

    demo = _instance(demo, values)
    # The controls drawn in the figure do not work in a picture.
    hidden = [widget.ax for widget in demo._sliderWidgets.values()] \
        + [widget.ax for widget in demo._choiceWidgets.values()]
    if demo._has_sound():
        hidden.append(demo._playButton.ax)
    hidden += [button.ax for button in demo._toolButtons.values()]
    hidden += demo._extraAxes
    for axes in hidden:
        axes.set_visible(False)

    picture = widgets.Output()
    sound = widgets.Output()

    def redraw():
        with picture:
            picture.clear_output(wait=True)
            display(demo.figure)

    controls = {}
    style = {'description_width': '45%'}
    layout = widgets.Layout(width='70%')
    for name, label, low, high, _, step in demo.sliders:
        controls[name] = widgets.FloatSlider(
            value=demo.values[name], min=low, max=high, step=step,
            description=translate(label), continuous_update=False,
            style=style, layout=layout)
    for name, label, options in demo.choices:
        controls[name] = widgets.Dropdown(
            options=[(translate(option), option) for option in options],
            value=demo.values[name], description=translate(label),
            style=style, layout=layout)

    def changed(change, name):
        demo.set(name, change['new'])
        redraw()

    for name, control in controls.items():
        control.observe(lambda change, name=name: changed(change, name),
                        names='value')
    children = [picture] + list(controls.values())
    if demo._has_sound():
        button = widgets.Button(description=translate('Play'))

        def play(_):
            with sound:
                sound.clear_output(wait=True)
                player = audio(demo)
                player.autoplay = True
                display(player)

        button.on_click(play)
        controls['play'] = button
        children += [button, sound]
    redraw()
    box = widgets.VBox(children)
    box.demo, box.controls = demo, controls
    return box


def show(demo, **values):
    """
    Show a demonstration in a notebook: with the controls of `interact`
    when ipywidgets is installed, and as a plain picture when it is not.
    """
    try:
        import ipywidgets  # noqa: F401
    except ImportError:
        return _instance(demo, values).figure
    return interact(demo, **values)
