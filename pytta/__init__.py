# -*- coding: utf-8 -*-
"""
This is a package developed to perform acoustic and vibration measurements
and signal analysis.

To get started, try:

    >>> import pytta

    >>> pytta.default()
    >>> pytta.list_devices()

    >>> mySignal = pytta.generate.sweep()
    >>> mySignal.plot_freq()  # same as pytta.plot_freq(mySignal)

Our current dependencies are:

    * Numpy
    * Scipy
    * Matplotlib
    * Numba
    * h5py
    * SoundDevice
    * SoundFile

PyTTa is now a multi-paradigm toolbox, which may change in the future. We aim
from now on to be more Pythonic, and therefore more object-oriented. For now,
we have classes and functions operating together to provide a working
environment for acoustical measurements and post-processing.

The toolbox' structure is presented next.


Sub-packages:
-------------

    * pytta.classes:
        main classes intended to do measurements (Rec, PlayRec and
        FRFMeasurement), handle signals/processed data (SignalObj and
        Analysis), handle streaming functionalities (Monitor and Streaming),
        filter (OctFilter), communicate with some hardware (LJU3EI1050),
        and also intended for new features whose should have an
        object-oriented implementation. The main classes are called from the
        toolbox's top-level (e.g. pytta.SignalObj, pytta.Analysis, ...);

    * pytta.utils:
        contains simple tools which help to keep things modularized and make
        more accessible the reuse of some operations. Intended to hold tools
        (classes and functions) whose operate built-in python classes, NumPy
        arrays, and other stuff not contained by the pytta.classes subpackage;

    * pytta.apps:
        applications built from the toolbox's functionalities. The apps
        are called from the top-level (e.g. pytta.roomir);


Modules:
--------

    * pytta.functions:
        assistant functions intended to manipulate and visualize multiple
        signals and analyses stored as SignalObj and Analysis objects. These
        functions are called from the toolbox's top-level (e.g.
        pytta.plot_time, pytta.plot_waterfall, ...);

    * pytta.generate:
        functions for signal synthesis and measurement configuration;

    * pytta.rooms (DEPRECATED):
        room acoustics parameters calculation according to ISO 3382-1;

    * pytta.iso3741:
        calculations according to the standard;

    * pytta.interop:
        conversion to and from pyfar signals;

    * pytta.decay:
        energy decays with several slopes (Xiang et al.);

    * pytta.nonlinear:
        harmonic responses with the synchronized swept sine;

    * pytta.iso16283:
        field measurement of sound insulation (ISO 16283);

    * pytta.iso9613_2:
        attenuation of sound outdoors (ISO 9613-2);

    * pytta.speech:
        speech intelligibility index and STOI;

    * pytta.iso3744:
        sound power level over a reflecting plane (ISO 3744);

    * pytta.uncertainty:
        measurement uncertainty by the GUM;

    * pytta.nbr15575:
        acoustic performance levels of dwellings (ABNT NBR 15575);

    * pytta.noise_criteria:
        NC, NR and RC ratings of room noise;

    * pytta.nbr10151:
        assessment of community noise (ABNT NBR 10151);

    * pytta.occupational:
        occupational exposure to noise (NR 15 and NHO 01);

    * pytta.hearing_protection:
        ratings of hearing protectors and the protected level;

    * pytta.intermodulation:
        intermodulation distortion with two tones (IEC 60268-3);

    * pytta.waterfall:
        cumulative spectral decay and burst decay;

    * pytta.excitation:
        test signals with a controlled crest factor;

    * pytta.compression:
        compression and level linearity over a series of levels;

    * pytta.insitu:
        in situ absorption by the subtraction method;

    * pytta.damping:
        loss factor of a mode by bandwidth, decay and circle fit;

    * pytta.voice:
        voice analysis: pitch, formants, jitter, shimmer and HNR;

    * pytta.exchange:
        text files of other measurement programs (FRD, ZMA, REW);

    * pytta.reports:
        test reports of field sound insulation (ISO 16283-1);

    * pytta.meter:
        block-based sound level meter and event logger;

    * pytta.validation:
        room acoustic parameters against decays of known parameters;

    * pytta.edu:
        teaching material: calculations and interactive demonstrations;

    * pytta.iso3745:
        sound power level in anechoic and hemi-anechoic rooms (ISO 3745);

    * pytta.strength:
        sound strength G of a room (ISO 3382-1);

    * pytta.frf:
        frequency response estimators H1, H2 and Hv with coherence and random error;

    * pytta.latency:
        latency and clock drift between played and recorded signals;

    * pytta.microphone:
        frequency response correction of a measurement microphone;

    * pytta.iec61260:
        verification of fractional-octave-band filters against IEC 61260-1;

    * pytta.hearing:
        thresholds of hearing (ISO 389-7) and equal-loudness contours (ISO 226);

    * pytta.gammatone:
        gammatone filterbank on the ERB-rate scale;

    * pytta.masking:
        masking by the power spectrum model with roex auditory filters;

    * pytta.headphones:
        calibration and equalization of headphones;

    * pytta.transforms:
        Walsh-Hadamard, cepstrum, Hilbert and wavelet transforms;

    * pytta.adaptive:
        adaptive filters (LMS, NLMS, RLS) and active noise control by filtered-x LMS;

    * pytta.localization:
        source localization with microphone arrays (GCC-PHAT, delay-and-sum);

    * pytta.modal:
        experimental modal analysis (peak picking, least squares fit, mode shapes, MAC);

    * pytta.machinery:
        rotating machinery: order tracking, speed maps and bearing envelope analysis;

    * pytta.features:
        audio features: mel spectrogram, MFCC and onset detection;

    * pytta.crossover:
        loudspeaker crossovers: Butterworth and Linkwitz-Riley filters and their sum;

    * pytta.audiometry:
        pure-tone audiometry: ascending method of ISO 8253-1, audiogram, pure-tone average;

    * pytta.speechtest:
        speech-in-noise test: adaptive speech reception threshold;

    * pytta.psychophysics:
        adaptive procedures for thresholds (staircases, stochastic approximation, Bayesian);

    * pytta.binaural:
        binaural cues (ITD, ILD), spherical head model and rendering for headphones;

    * pytta.stage:
        stage support ST early and late (ISO 3382-1, Annex C);

    * pytta.diffusion:
        diffusion coefficient of surfaces and a model of Schroeder diffusers;

    * pytta.mpp:
        microperforated panel absorbers (model of Maa);

    * pytta.porousfit:
        flow resistivity of a porous absorber from its absorption (Delany and Bazley);

    * pytta.monitoring:
        long-term noise monitoring: L_den, statistical levels and events;

    * pytta.session:
        measurement session as a project folder, and batch analysis of audio files;

    * pytta.fdtd:
        sound waves in two dimensions by finite differences in the time domain;

    * pytta.multilayer:
        sound insulation of layered walls by transfer matrices;

    * pytta.sea:
        statistical energy analysis: power balance between subsystems;

    * pytta.noisemap:
        noise maps from point sources with the attenuations of ISO 9613-2;

    * pytta.fem2d:
        finite elements in two dimensions: modes and response of a room of any shape;

    * pytta.elements:
        library of finite elements: triangles, quadrilaterals, tetrahedra, hexahedra and prisms, linear and quadratic;

    * pytta.meshing:
        free mesh generator for any plan, and reading and writing of mesh files;


You can find usage examples in the toolbox's examples folder.

For further information, check the sub-packages' and modules' documentation.

The documentation is also available at:

    https://pytta.readthedocs.io/


Created on Fri May 25 2018

@authors:
    João Vitor Gutkoski Paes, joao.paes@eac.ufsm.br
    Matheus Lazarin, matheus.lazarin@eac.ufsm.br

"""

# Importing .py files as submodules
from ._properties import default

# Instantiate the Default parameters to be loaded by other
# methods and function calls

from .classes import SignalObj, ImpulsiveResponse,\
    Measurement, RecMeasure, PlayRecMeasure, FRFMeasure,\
    Streaming, Monitor,\
    OctFilter, weighting,\
    Analysis, RoomAnalysis
from .classes import set_precision, get_precision

from . import _h5utils
from . import _plot
from . import generate
from . import utils
from . import rooms
from . import iso3741
from . import interop
from . import decay
from . import nonlinear
from . import iso16283
from . import iso9613_2
from . import speech
from . import iso3744
from . import uncertainty
from . import nbr15575
from . import noise_criteria
from . import nbr10151
from . import occupational
from . import hearing_protection
from . import intermodulation
from . import waterfall
from . import excitation
from . import compression
from . import insitu
from . import damping
from . import voice
from . import exchange
from . import reports
from . import meter
from . import validation
from . import edu
from . import iso3745
from . import strength
from . import frf
from . import latency
from . import microphone
from . import iec61260
from . import hearing
from . import gammatone
from . import masking
from . import headphones
from . import transforms
from . import adaptive
from . import localization
from . import modal
from . import machinery
from . import features
from . import crossover
from . import audiometry
from . import speechtest
from . import psychophysics
from . import binaural
from . import stage
from . import diffusion
from . import mpp
from . import porousfit
from . import monitoring
from . import session
from . import fdtd
from . import multilayer
from . import sea
from . import noisemap
from . import fem2d
from . import elements
from . import meshing

from .functions import read_wav, write_wav, merge, split, \
    list_devices, print_devices, get_device_from_user,\
    fft_convolve, find_delay, corr_coef, resample,\
    peak_time, save, load, plot_time, plot_time_dB, plot_freq,\
    plot_bars, plot_spectrogram, plot_waterfall, SPL

# Must go on v0.1.0 (DEPRECATED)
from .functions import fft_degree

from .apps import roomir

__version__ = '0.1.2a'  # package version

# package submodules and scripts to be called as pytta.something
__all__ = [  # Apps
           'roomir',

           # Submodules
           'generate',
           'utils',
           'iso3741',
           'interop',
           'decay',
           'nonlinear',
           'iso16283',
           'iso9613_2',
           'speech',
           'iso3744',
           'uncertainty',
           'nbr15575',
           'noise_criteria',
           'nbr10151',
           'occupational',
           'hearing_protection',
           'intermodulation',
           'waterfall',
           'excitation',
           'compression',
           'insitu',
           'damping',
           'voice',
           'exchange',
           'reports',
           'meter',
           'validation',
           'edu',
           'iso3745',
           'strength',
           'frf',
           'latency',
           'microphone',
           'iec61260',
           'hearing',
           'gammatone',
           'masking',
           'headphones',
           'transforms',
           'adaptive',
           'localization',
           'modal',
           'machinery',
           'features',
           'crossover',
           'audiometry',
           'speechtest',
           'psychophysics',
           'binaural',
           'stage',
           'diffusion',
           'mpp',
           'porousfit',
           'monitoring',
           'session',
           'fdtd',
           'multilayer',
           'sea',
           'noisemap',
           'fem2d',
           'elements',
           'meshing',
           'rooms',

           # Functions
           'merge',
           'split',
           'fft_convolve',
           'read_wav',
           'write_wav',
           'SPL',
           'list_devices',
           'print_devices',
           'get_device_from_user',
           'find_delay',
           'resample',
           'corr_coef',
           'peak_time',
           'save',
           'load',
           'weighting',
           'plot_time',
           'plot_time_dB',
           'plot_freq',
           'plot_bars',
           'plot_spectrogram',
           'plot_waterfall',

           # Classes
           'RecMeasure',
           'PlayRecMeasure',
           'FRFMeasure',
           'SignalObj',
           'ImpulsiveResponse',
           'Analysis',
           'RoomAnalysis',
           'OctFilter',
           'Monitor',
           'Streaming',

           # Functions
           'set_precision',
           'get_precision',

           # Objects
           'default']
