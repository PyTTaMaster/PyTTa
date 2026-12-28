# -*- coding: utf-8 -*-
"""
Teaching material: calculations and interactive demonstrations for courses
of acoustics.

Each module has plain functions, to be used in exercises and reports, and
windows in which the student changes a number with a slider and sees, and
often hears, what it does. The windows are built on matplotlib, which
PyTTa already needs, and every one of them can also be driven from a
notebook or a script through its methods.

Available modules:

    * pytta.edu.signals:
        sampling and aliasing, quantization, windows and leakage,
        convolution step by step;

    * pytta.edu.waves:
        standing waves, beats, interference, the Doppler effect and room modes;

    * pytta.edu.listening:
        adaptive threshold measurements, the psychometric function and hearing demonstrations;

    * pytta.edu.comparison:
        ABX and MUSHRA listening tests, with their statistics;

    * pytta.edu.roomdesign:
        reverberation time by Sabine, Eyring and Arau-Puchades, with a table of materials;

    * pytta.edu.auralization:
        image sources in a rectangular room and convolution, to hear a room;

    * pytta.edu.insulation:
        predicted sound insulation of single and double walls, with Rw;

    * pytta.edu.analogies:
        electrical, mechanical and acoustic analogies, with a circuit solver;

    * pytta.edu.mufflers:
        reactive silencers in ducts by transfer matrices;

    * pytta.edu.boxes:
        a loudspeaker in a sealed or vented box from its Thiele-Small parameters;

    * pytta.edu.arrays:
        directivity of line arrays, the piston and first-order microphones;

    * pytta.edu.vibration:
        vibration isolation and the dynamic absorber;

    * pytta.edu.synthesis:
        additive, FM and plucked-string synthesis, a reverberator, an equalizer and a compressor;

    * pytta.edu.tuning:
        temperaments, beats and the inharmonicity of strings;

    * pytta.edu.steps:
        calculations of the standards shown step by step;

The controls of the windows can be shown in Brazilian Portuguese:

    >>> pytta.edu.set_language('pt')

    * pytta.edu.check:
        automatic checking of the answers of a laboratory script;

    * pytta.edu.menu:
        the menu of the demonstrations, also as python -m pytta.edu;

    * pytta.edu.transducers:
        the muffler circuit and the microphone capsules as lumped circuits;

    * pytta.edu.notebook:
        the demonstrations with the controls of a Jupyter notebook;

    * pytta.edu.labs:
        the answer key and the marking of the laboratory scripts;

    * pytta.edu.measure:
        a first room measurement, with the sound card or a simulated room;
"""

from ._language import set_language, get_language
from . import signals
from . import waves
from . import listening
from . import comparison
from . import roomdesign
from . import auralization
from . import insulation
from . import analogies
from . import mufflers
from . import boxes
from . import arrays
from . import vibration
from . import synthesis
from . import tuning
from . import steps
from . import check
from . import menu
from . import transducers
from . import notebook
from . import labs
from . import measure

__all__ = ['set_language', 'get_language', 'signals', 'waves', 'listening', 'comparison', 'roomdesign', 'auralization', 'insulation', 'analogies', 'mufflers', 'boxes', 'arrays', 'vibration', 'synthesis', 'tuning', 'steps', 'check', 'menu', 'transducers', 'notebook', 'labs', 'measure']
