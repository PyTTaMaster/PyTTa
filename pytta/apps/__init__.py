#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Applications sub-package.

This sub-package contains applications built from the toolbox's
functionalities. The apps are called from the top-level (e.g. pytta.roomir).

Available apps:
---------------
    
    * pytta.roomir:
        Room impulsive response acquisition and post-processing;

    * pytta.apps.voicelab:
        Interactive window for the analysis of a voice (pitch, formants,
        intensity, jitter, shimmer);

    * pytta.apps.analyzer:
        Real-time analyzer of the input of the sound card: spectrum,
        one-third-octave levels, spectrogram and level;

    * pytta.apps.studio:
        One window with a menu of the interactive tools of PyTTa, also
        as `python -m pytta.apps.studio`;

Created on Sun Jun 23 15:02:03 2019

@author: Matheus Lazarin - matheus.lazarin@eac.ufsm.br

"""

from pytta.apps import roomir
from pytta.apps import voicelab
from pytta.apps import studio
from pytta.apps import analyzer

__all__ = ['roomir', 'voicelab', 'studio', 'analyzer']
