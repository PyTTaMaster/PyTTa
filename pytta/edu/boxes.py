# -*- coding: utf-8 -*-
"""
A loudspeaker in a sealed or a vented box, from its Thiele-Small
parameters.

At low frequencies a driver in a box is an acoustic circuit in direct
analogy, with the sound pressure as the voltage and the volume velocity as
the current. The driver is a pressure source in series with its acoustic
mass Mas, compliance Cas and resistances; a sealed box adds the compliance
of its air, Cab = Vb / (rho c^2), in series; and a vented box puts the
mass of the air in the port in parallel with that compliance, so that box
and port resonate at fb and the port takes over the radiation there. The
sound far away comes from the net volume velocity that leaves the box.

The circuit is solved as it stands, which gives the response, the cone
excursion, the velocity of the air in the port and the electrical
impedance. For the two boxes with no losses it reproduces the transfer
functions of Small (1972, 1973):

    * sealed: a second-order high-pass with fc = fs (1 + a)^(1/2) and
      Qtc = Qts (1 + a)^(1/2), where a = Vas / Vb;
    * vented: a fourth-order high-pass, which for Qts = 0.383, Vb =
      Vas / 1.414 and fb = fs is the Butterworth alignment, 3 dB down
      at fs.

The driver is a rigid piston in an infinite baffle, radiating into half
space, with its voice-coil inductance left out and no mass load of the air
on the cone beyond what the parameters already hold. The model is for the
range of the piston, up to a few hundred hertz.

References:

    * R. H. Small, "Closed-box loudspeaker systems, Part I: Analysis",
      J. Audio Eng. Soc. 20 (10), 798-808, 1972.
    * R. H. Small, "Vented-box loudspeaker systems, Part I: Small-signal
      analysis", J. Audio Eng. Soc. 21 (5), 363-372, 1973.

Available functions and windows:

    >>> pytta.edu.boxes.driver_elements(fs, Qes, Qms, Vas, Sd, Re)
    >>> pytta.edu.boxes.box_response(frequencies, driver, Vb, fb)
    >>> pytta.edu.boxes.sealed_alignment(fs, Qts, Vas, Vb)
    >>> pytta.edu.boxes.port_length(fb, Vb, radius)
    >>> pytta.edu.boxes.BoxDesigner()
"""

import numpy as np

from ._demo import Demo


__all__ = ['driver_elements', 'box_response', 'sealed_alignment',
           'port_length', 'BoxDesigner']

RHO0, C0 = 1.21, 343.


def driver_elements(fs, Qes, Qms, Vas, Sd, Re):
    """
    Elements of the acoustic circuit of a driver from its Thiele-Small
    parameters.

    Parameters (default), (type):
    ------------------------------

        * fs (), (float):
            resonance frequency of the driver in free air, in Hz;

        * Qes, Qms (), (float):
            electrical and mechanical quality factors;

        * Vas (), (float):
            volume of air with the compliance of the suspension, in m3;

        * Sd (), (float):
            effective area of the cone, in m2;

        * Re (), (float):
            resistance of the voice coil, in ohms;

    Return (type):
    --------------

        * driver (dict):
            'Cas' = Vas / (rho c^2), 'Mas' = 1 / (ws^2 Cas),
            'Ras' = ws Mas / Qms, the mechanical losses,
            'Rae' = ws Mas / Qes, the electrical damping seen from the
            acoustic side, which is Bl^2 / (Re Sd^2), 'Bl', 'Sd', 'Re',
            'fs' and 'Qts' = Qes Qms / (Qes + Qms).
    """
    ws = 2 * np.pi * fs
    Cas = Vas / (RHO0 * C0**2)
    Mas = 1 / (ws**2 * Cas)
    Rae = ws * Mas / Qes
    return {'Cas': Cas, 'Mas': Mas, 'Ras': ws * Mas / Qms, 'Rae': Rae,
            'Bl': Sd * np.sqrt(Re * Rae), 'Sd': Sd, 'Re': Re, 'fs': fs,
            'Qts': Qes * Qms / (Qes + Qms)}


def box_response(frequencies, driver, Vb, fb=None, Ql=np.inf, voltage=2.83,
                 distance=1.):
    """
    Response of a driver in a sealed or a vented box.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * driver (), (dict):
            the dict of `driver_elements`;

        * Vb (), (float):
            net volume of the box, in m3;

        * fb (None), (float):
            tuning frequency of the port, in Hz. None is a sealed box;

        * Ql (np.inf), (float):
            quality factor of the leakage losses of a vented box at fb.
            Real boxes have 5 to 20; the default has no losses;

        * voltage (2.83), (float):
            voltage at the terminals, in volts rms. 2.83 V is 1 W into
            8 ohms;

        * distance (1.), (float):
            distance of the listener, in metres, in half space;

    Return (type):
    --------------

        * result (dict):

            - 'spl': sound pressure level at the listener, in dB re
              20 uPa;
            - 'response': the complex response normalized to the level
              of the driver well above its resonance, which goes to 1;
            - 'excursion': peak excursion of the cone, in metres;
            - 'portVelocity': volume velocity in the port over its
              share of the total, complex, zero for a sealed box;
            - 'impedance': electrical impedance at the terminals, in
              ohms.
    """
    w = 2 * np.pi * np.asarray(frequencies, dtype=float)
    d = driver
    Cab = Vb / (RHO0 * C0**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        Zmoving = d['Ras'] + 1j * w * d['Mas'] + 1 / (1j * w * d['Cas'])
        Zdriver = d['Rae'] + Zmoving
        # Admittances of what is behind the cone: the air of the box and,
        # in a vented box, the port and a leak beside it. Working with
        # admittances keeps the frequency fb, where the box and the port
        # resonate and take no volume velocity, finite.
        Yair = 1j * w * Cab
        if fb is None:
            Ybox = Yair
        else:
            wb = 2 * np.pi * fb
            Ybox = Yair + wb**2 * Cab / (1j * w) \
                + (0 if np.isinf(Ql) else wb * Cab / Ql)
        pressure = voltage * d['Bl'] / (d['Re'] * d['Sd'])
        cone = pressure * Ybox / (1 + Ybox * Zdriver)
        # Of the volume velocity of the cone, the part that compresses the
        # air of the box is what radiates: the port moves against the
        # cone.
        net = pressure * Yair / (1 + Ybox * Zdriver)
        radiated = RHO0 * w * np.abs(net) / (2 * np.pi * distance)
        port = cone - net if fb is not None else np.zeros(w.size, complex)
        impedance = d['Re'] + (d['Bl'] / d['Sd'])**2 * Ybox \
            / (1 + Ybox * Zmoving)
        # Above its resonance the cone is controlled by its mass.
        reference = pressure / (1j * w * d['Mas'])
        spl = 20 * np.log10(radiated / 2e-5)
    return {'spl': spl, 'response': net / reference,
            'excursion': np.sqrt(2) * np.abs(cone) / (w * d['Sd']),
            'portVelocity': port, 'impedance': impedance}


def sealed_alignment(fs, Qts, Vas, Vb):
    """
    Resonance frequency and total quality factor of a driver in a sealed
    box: fc = fs (1 + Vas / Vb)^(1/2) and Qtc = Qts (1 + Vas / Vb)^(1/2).
    Qtc = 0.707 is the flattest response, with -3 dB at fc.
    """
    factor = np.sqrt(1 + Vas / Vb)
    return fs * factor, Qts * factor


def port_length(fb, Vb, radius):
    """
    Length of a round port that tunes a box of volume Vb to fb, in
    metres, from the acoustic mass rho (l + 1.46 a) / (pi a^2) that
    resonates with the air of the box: one end of the port flanged, at
    the wall of the box, and the other free, inside it. A negative
    result means that the port is too narrow for that tuning.
    """
    Cab = Vb / (RHO0 * C0**2)
    Map = 1 / ((2 * np.pi * fb)**2 * Cab)
    return Map * np.pi * radius**2 / RHO0 - 1.46 * radius


class BoxDesigner(Demo):
    """
    A driver in a sealed or a vented box: the response, the cone
    excursion and the impedance as the volume and the tuning change.

    The driver starts as one of 8 inches with fs = 40 Hz, Qts = 0.38 and
    Vas = 60 l.
    """

    title = 'Loudspeaker in a box'
    figureSize = (10.5, 8)
    sliders = (('fs', 'Driver fs [Hz]', 20., 100., 40., 1.),
               ('Qts', 'Driver Qts', 0.2, 1.2, 0.38, 0.01),
               ('Vas', 'Driver Vas [l]', 5., 300., 60., 1.),
               ('Vb', 'Box volume [l]', 3., 300., 42., 1.),
               ('fb', 'Port tuning [Hz]', 15., 100., 40., 1.))
    choices = (('box', 'Box', ('vented', 'sealed')),)

    def build(self, area):
        grid = area.subgridspec(3, 1, hspace=0.25)
        self._frequency = np.geomspace(10., 500., 300)
        self._lines = []
        labels = ('Level at 1 m, 2.83 V [dB]', 'Excursion [mm]',
                  '|Ze| [ohm]')
        for row, label in enumerate(labels):
            axes = self.figure.add_subplot(grid[row])
            line, = axes.semilogx(self._frequency, self._frequency,
                                  color=('tab:blue', 'tab:green',
                                         'tab:red')[row])
            axes.set_ylabel(label, fontsize=8)
            axes.grid(True, which='both', linewidth=0.3)
            self._lines.append((axes, line))
        self._lines[-1][0].set_xlabel('Frequency [Hz]')

    def result(self):
        """The dict of `box_response` for the box of the window."""
        v = self.values
        # The quality factors keep Qms = 5 and take Qes from Qts.
        Qms = 5.
        Qes = v['Qts'] * Qms / (Qms - v['Qts'])
        driver = driver_elements(v['fs'], Qes, Qms, v['Vas'] * 1e-3, 0.022,
                                 6.)
        return box_response(self._frequency, driver, v['Vb'] * 1e-3,
                            v['fb'] if v['box'] == 'vented' else None)

    @property
    def cutoff(self):
        """Frequency where the response is 3 dB below its level at
        500 Hz, in Hz."""
        level = 20 * np.log10(np.abs(self.result()['response']))
        below = np.flatnonzero(level < level[-1] - 3.01)
        return float(self._frequency[below[-1]]) if below.size else np.nan

    def draw(self):
        result = self.result()
        curves = (result['spl'], 1000 * result['excursion'],
                  np.abs(result['impedance']))
        for (axes, line), curve in zip(self._lines, curves):
            line.set_ydata(curve)
            low = np.max(curve) - 30 if axes is self._lines[0][0] else 0.
            axes.set_ylim(low, 1.08 * np.max(curve) + 1e-9)
        text = '%s box, -3 dB at %.0f Hz' % (self.values['box'],
                                             self.cutoff)
        if self.values['box'] == 'sealed':
            text += ', Qtc = %.2f' % sealed_alignment(
                self.values['fs'], self.values['Qts'], self.values['Vas'],
                self.values['Vb'])[1]
        self._lines[0][0].set_title(text, fontsize=9)
