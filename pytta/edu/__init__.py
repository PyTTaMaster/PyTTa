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
"""

from . import signals
from . import waves
from . import listening

__all__ = ['signals', 'waves', 'listening']
