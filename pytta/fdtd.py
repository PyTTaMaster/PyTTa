# -*- coding: utf-8 -*-
"""
Sound waves in two dimensions by finite differences in the time domain
(FDTD).

The room is a grid of square cells. Each cell holds a sound pressure and
each face between two cells a particle velocity, and the two are
advanced in turn in small steps of time, with the two equations of
linear acoustics:

    rho0 dv/dt = -grad p        dp/dt = -rho0 c0^2 div v

Nothing is assumed about the field: reflection, diffraction around an
edge, interference and room modes all come out of the same few lines.
It is the method for low frequencies and small spaces, where rays do
not describe sound, and it is slow at high frequencies, because the
cells have to be some ten times smaller than the wavelength.

    * walls and obstacles are rigid by default. A wall can absorb, with
      a real admittance: 0 is rigid and 1 lets a wave at normal
      incidence pass without reflection, as an open window;
    * the time step is nine tenths of the largest one that is stable,
      dx / (c0 2^(1/2));
    * the grid is in two dimensions. Sound spreads in a plane, as from
      a line source, so levels fall 3 dB per doubling of distance and a
      pulse leaves a tail behind it. Times, modes and diffraction
      patterns are those of the section of a real room; levels are not.

The scheme is the standard staggered-grid leapfrog (Yee's scheme for
acoustics, as in Botteldooren, J. Acoust. Soc. Am. 98, 1995), written
from memory and checked by the tests against travel times and modes.

Available functions and window:

    >>> pytta.fdtd.pulse(numSteps, timeStep, frequency)
    >>> pytta.fdtd.simulate(shape, cellSize, numSteps, source)
    >>> pytta.fdtd.FDTDPanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['time_step', 'pulse', 'simulate', 'FDTDPanel']

RHO0, C0 = 1.21, 343.


def time_step(cellSize, speedOfSound=C0):
    """Time step of the simulation, in seconds: 0.9 dx / (c 2^(1/2)),
    nine tenths of the largest one that is stable with rigid walls.
    At that limit itself the absorbing walls make the scheme blow
    up."""
    return 0.9 * cellSize / (speedOfSound * np.sqrt(2.))


def pulse(numSteps, timeStep, frequency):
    """
    A short pulse without a mean value, the second derivative of a
    Gaussian (Ricker wavelet), whose spectrum peaks at `frequency`. A
    source with a mean value would pump a closed room up.
    """
    time = np.arange(numSteps) * timeStep - 1.5 / frequency
    argument = (np.pi * frequency * time)**2
    return (1 - 2 * argument) * np.exp(-argument)


def simulate(shape, cellSize, numSteps, source, signal=None, receivers=(),
             admittance=0., solid=None, snapshots=(), speedOfSound=C0):
    """
    Run the simulation.

    Parameters (default), (type):
    ------------------------------

        * shape (), (tuple):
            number of cells along x and y;

        * cellSize (), (float):
            side of a cell, in metres. A tenth of the shortest
            wavelength of interest, or less;

        * numSteps (), (int):
            number of time steps, each of `time_step(cellSize)`;

        * source (), (tuple):
            cell of the source, (ix, iy);

        * signal (None), (array-like):
            what the source injects at each step. None takes a
            `pulse` with a wavelength of 12 cells;

        * receivers (()), (list):
            cells where the pressure is recorded, each (ix, iy);

        * admittance (0.), (float | sequence of 4):
            normalized admittance of the outer walls, one value or
            (x = 0, x = Lx, y = 0, y = Ly), from 0, rigid, to 1,
            absorbing;

        * solid (None), (ndarray of bool):
            cells that are rigid obstacles, of the given shape;

        * snapshots (()), (list):
            steps at which the pressure field is kept;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * result (dict):

            - 'time': instant of each step, in seconds;
            - 'receivers': pressure at each receiver, (steps,
              receivers);
            - 'snapshots': the fields kept, by step;
            - 'pressure': the field at the end;
            - 'timeStep': in seconds.
    """
    nx, ny = shape
    dt = time_step(cellSize, speedOfSound)
    if signal is None:
        signal = pulse(numSteps, dt, speedOfSound / (12 * cellSize))
    signal = np.asarray(signal, dtype=float)
    beta = np.broadcast_to(np.asarray(admittance, dtype=float), (4,))
    if np.any(beta < 0) or np.any(beta > 1):
        raise ValueError("The admittance of a wall goes from 0 to 1.")
    p = np.zeros((nx, ny))
    vx = np.zeros((nx + 1, ny))
    vy = np.zeros((nx, ny + 1))
    if solid is not None:
        solid = np.asarray(solid, dtype=bool)
        blockedX = solid[1:, :] | solid[:-1, :]
        blockedY = solid[:, 1:] | solid[:, :-1]
    recorded = np.zeros((numSteps, len(receivers)))
    kept = {}
    wanted = set(int(step) for step in snapshots)
    velocityFactor = dt / (RHO0 * cellSize)
    pressureFactor = RHO0 * speedOfSound**2 * dt / cellSize
    impedance = RHO0 * speedOfSound
    for step in range(numSteps):
        vx[1:-1, :] -= velocityFactor * (p[1:, :] - p[:-1, :])
        vy[:, 1:-1] -= velocityFactor * (p[:, 1:] - p[:, :-1])
        # Walls: the velocity into the wall is the pressure in front of
        # it times the admittance.
        vx[0, :] = -beta[0] * p[0, :] / impedance
        vx[-1, :] = beta[1] * p[-1, :] / impedance
        vy[:, 0] = -beta[2] * p[:, 0] / impedance
        vy[:, -1] = beta[3] * p[:, -1] / impedance
        if solid is not None:
            vx[1:-1, :][blockedX] = 0.
            vy[:, 1:-1][blockedY] = 0.
        p -= pressureFactor * (vx[1:, :] - vx[:-1, :]
                               + vy[:, 1:] - vy[:, :-1])
        if step < signal.size:
            p[source] += signal[step]
        if solid is not None:
            p[solid] = 0.
        for index, cell in enumerate(receivers):
            recorded[step, index] = p[cell]
        if step in wanted:
            kept[step] = p.copy()
    return {'time': np.arange(numSteps) * dt, 'receivers': recorded,
            'snapshots': kept, 'pressure': p, 'timeStep': dt}


class FDTDPanel(Demo):
    """
    A pulse in a room of 6 m by 4 m, seen from above at the instant
    chosen, and the pressure at a listener along time. The scenes show
    reflection from rigid walls, the shadow and the diffraction of a
    barrier, the two waves from a wall with two openings, and a room
    whose walls absorb.
    """

    title = 'Waves by finite differences'
    figureSize = (10.5, 7.5)
    sliders = (('time', 'Instant shown [ms]', 1., 40., 9., 0.5),
               ('frequency', 'Centre frequency of the pulse [Hz]', 200.,
                900., 500., 25.))
    choices = (('scene', 'Scene', ('empty room', 'barrier', 'two openings',
                                   'absorbing walls')),)
    cellSize = 0.05
    shape = (120, 80)
    sourceCell = (20, 40)
    listenerCell = (100, 40)

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.3, height_ratios=(2.3, 1))
        self.fieldAxes = self.figure.add_subplot(grid[0])
        self.signalAxes = self.figure.add_subplot(grid[1])

    def obstacles(self):
        """The rigid cells of the scene."""
        solid = np.zeros(self.shape, dtype=bool)
        if self.values['scene'] == 'barrier':
            solid[58:61, :48] = True
        elif self.values['scene'] == 'two openings':
            solid[58:61, :] = True
            solid[58:61, 26:32] = False
            solid[58:61, 48:54] = False
        return solid

    def draw(self):
        dt = time_step(self.cellSize)
        steps = int(round(0.040 / dt))
        shown = min(int(round(self.values['time'] / 1000. / dt)), steps - 1)
        solid = self.obstacles()
        result = simulate(
            self.shape, self.cellSize, steps, self.sourceCell,
            pulse(steps, dt, self.values['frequency']),
            receivers=[self.listenerCell],
            admittance=1. if self.values['scene'] == 'absorbing walls'
            else 0., solid=solid, snapshots=[shown])
        self.result = result
        field = result['snapshots'][shown]
        nx, ny = self.shape
        extent = (0, nx * self.cellSize, 0, ny * self.cellSize)
        limit = 0.25 * np.max(np.abs(result['receivers'])) + 1e-12
        limit = max(limit, 0.05 * np.max(np.abs(field)))
        axes = self.fieldAxes
        axes.clear()
        axes.imshow(np.ma.masked_array(field, solid).T, origin='lower',
                    extent=extent, cmap='RdBu_r', vmin=-limit, vmax=limit)
        axes.imshow(np.ma.masked_array(np.ones(self.shape), ~solid).T,
                    origin='lower', extent=extent, cmap='gray', vmin=0,
                    vmax=2)
        for cell, marker, label in ((self.sourceCell, '*', 'source'),
                                    (self.listenerCell, 'o', 'listener')):
            axes.plot((cell[0] + 0.5) * self.cellSize,
                      (cell[1] + 0.5) * self.cellSize, marker, color='C2',
                      markersize=9, label=label)
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
        axes.legend(loc='upper right', fontsize=8, ncol=2)
        axes = self.signalAxes
        axes.clear()
        axes.plot(1000 * result['time'], result['receivers'][:, 0],
                  color='C0')
        axes.axvline(1000 * shown * dt, color='C3', linestyle='--')
        axes.set_xlabel('Time [ms]')
        axes.set_ylabel('Pressure at the listener')
