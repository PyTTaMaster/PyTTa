# -*- coding: utf-8 -*-
"""
Long-term noise monitoring: what is computed from a day, or many days,
of levels logged by a sound level meter.

The meter stores a short equivalent level at regular steps, every second
or every minute. From that series:

    * `equivalent_level` is the level of the mean energy, L_eq;
    * `percentile_levels` are the statistical levels L_N, the level
      exceeded during N % of the time: L_90 for the background, L_10 for
      the peaks of traffic;
    * `period_levels` splits the day into day, evening and night, and
      `lden` combines the three into the day-evening-night level, with
      5 dB added to the evening and 10 dB to the night:

          L_den = 10 lg((12 x 10^(L_day/10) + 4 x 10^((L_evening+5)/10)
                         + 8 x 10^((L_night+10)/10)) / 24)

      with the default periods of the European directive 2002/49/EC:
      day from 7 to 19 h, evening from 19 to 23 h, night from 23 to 7 h.
      `ldn` is the older day-night level, with 10 dB added from 22 to
      7 h;
    * `events` finds the passages that stand above the background, an
      aircraft or a train, with the maximum level, the duration and the
      sound exposure level of each.

The levels are taken as they are logged, A-weighted or not. The
adjustments for tones and impulses and the uncertainty of ISO 1996 are
not here.

Available functions and window:

    >>> pytta.monitoring.equivalent_level(levels)
    >>> pytta.monitoring.percentile_levels(levels)
    >>> pytta.monitoring.period_levels(hours, levels)
    >>> pytta.monitoring.lden(day, evening, night)
    >>> pytta.monitoring.ldn(day, night)
    >>> pytta.monitoring.events(time, levels, threshold)
    >>> pytta.monitoring.MonitoringPanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['equivalent_level', 'percentile_levels', 'period_levels', 'lden',
           'ldn', 'events', 'MonitoringPanel']


def equivalent_level(levels, axis=None):
    """Equivalent continuous level of a series of levels of equal
    duration, in dB: 10 lg of the mean of 10^(L/10). Values that are
    not finite, as gaps in a log, are left out."""
    levels = np.asarray(levels, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10 * np.log10(np.nanmean(10**(levels / 10), axis=axis))


def percentile_levels(levels, percentages=(1, 10, 50, 90, 99)):
    """
    Statistical levels of a series of levels of equal duration.

    Return (type):
    --------------

        * result (dict):
            for each N given, the level L_N exceeded during N % of the
            time, in dB: the percentile 100 - N of the levels. L_90 is
            below L_10.
    """
    levels = np.asarray(levels, dtype=float)
    levels = levels[np.isfinite(levels)]
    return {number: float(np.percentile(levels, 100 - number))
            for number in percentages}


def period_levels(hours, levels, eveningStart=19., nightStart=23.,
                  dayStart=7.):
    """
    Equivalent level of the day, the evening and the night.

    Parameters (default), (type):
    ------------------------------

        * hours (), (array-like):
            hour of the day of each level, from 0 to 24 as a decimal,
            e.g. 13.5 for 13 h 30. Hours beyond 24, of a log longer
            than one day, are folded onto the day;

        * levels (), (array-like):
            levels of equal duration, in dB;

        * eveningStart (19.), (float), nightStart (23.), (float),
          dayStart (7.), (float):
            start of each period, in hours. The defaults are those of
            the directive 2002/49/EC; a country may shift them;

    Return (type):
    --------------

        * result (dict):
            'day', 'evening' and 'night', in dB, nan for a period
            without levels.
    """
    hours = np.mod(np.asarray(hours, dtype=float), 24.)
    levels = np.asarray(levels, dtype=float)
    day = (hours >= dayStart) & (hours < eveningStart)
    evening = (hours >= eveningStart) & (hours < nightStart)
    night = ~day & ~evening
    result = {}
    for name, mask in (('day', day), ('evening', evening), ('night', night)):
        result[name] = float(equivalent_level(levels[mask])) \
            if np.any(mask) else float('nan')
    return result


def lden(day, evening, night, hours=(12., 4., 8.)):
    """
    Day-evening-night level, in dB, from the levels of the three
    periods, with 5 dB added to the evening and 10 dB to the night.

    Parameters (default), (type):
    ------------------------------

        * day, evening, night (), (float):
            equivalent level of each period, in dB;

        * hours (12., 4., 8.), (tuple):
            length of each period, in hours.
    """
    total = hours[0] * 10**(day / 10) + hours[1] * 10**((evening + 5) / 10) \
        + hours[2] * 10**((night + 10) / 10)
    return float(10 * np.log10(total / sum(hours)))


def ldn(day, night):
    """Day-night level, in dB: 15 hours of day and 9 hours of night,
    from 22 to 7 h, with 10 dB added to the night."""
    return float(10 * np.log10((15 * 10**(day / 10)
                                + 9 * 10**((night + 10) / 10)) / 24))


def events(time, levels, threshold, minDuration=0.):
    """
    Passages that stand above a threshold.

    Parameters (default), (type):
    ------------------------------

        * time (), (array-like):
            instant of each level, in seconds, evenly spaced;

        * levels (), (array-like):
            levels, in dB;

        * threshold (), (float):
            an event is a run of levels at or above it, in dB. The
            background, e.g. L_90, plus 10 dB is a usual choice;

        * minDuration (0.), (float):
            shorter runs are left out, in seconds;

    Return (type):
    --------------

        * found (list of dict):
            for each event, 'start' and 'end', in seconds; 'duration';
            'maximum', the highest level; and 'exposure', the sound
            exposure level, the level that would hold the energy of the
            event in one second.
    """
    time = np.asarray(time, dtype=float)
    levels = np.asarray(levels, dtype=float)
    step = float(time[1] - time[0])
    above = np.concatenate([[False], levels >= threshold, [False]])
    starts = np.flatnonzero(~above[:-1] & above[1:])
    ends = np.flatnonzero(above[:-1] & ~above[1:])
    found = []
    for first, last in zip(starts, ends):
        duration = (last - first) * step
        if duration < minDuration:
            continue
        part = levels[first:last]
        found.append({'start': float(time[first]),
                      'end': float(time[first] + duration),
                      'duration': float(duration),
                      'maximum': float(np.max(part)),
                      'exposure': float(10 * np.log10(
                          np.sum(10**(part / 10)) * step))})
    return found


class MonitoringPanel(Demo):
    """
    One simulated day at a monitoring station, minute by minute: road
    traffic that follows the hours, and passages of aircraft. The three
    periods are shaded and the events marked, with the levels of the
    periods, L_den and the statistical levels. A few loud events at
    night move L_den more than many during the day.
    """

    title = 'Noise monitoring'
    figureSize = (10.5, 6.5)
    sliders = (('traffic', 'Traffic at midday [dB]', 45., 75., 62., 1.),
               ('quiet', 'Drop of the traffic at night [dB]', 0., 25., 12.,
                1.),
               ('flights', 'Aircraft by day', 0., 60., 12., 1.),
               ('night', 'Aircraft by night', 0., 20., 2., 1.),
               ('loud', 'Level of an aircraft [dB]', 60., 95., 80., 1.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def day(self):
        """The log of the day of the panel: the hour and the level of
        each minute."""
        hours = np.arange(1440) / 60.
        rng = np.random.default_rng(0)
        # Traffic: lowest at 3 h, with two rush hours.
        rhythm = 0.5 * (1 - np.cos(2 * np.pi * (hours - 3.) / 24.))
        traffic = self.values['traffic'] - self.values['quiet'] \
            * (1 - rhythm) + 1.5 * rng.standard_normal(hours.size)
        energy = 10**(traffic / 10)
        isNight = (hours >= 23.) | (hours < 7.)
        for count, pool in ((int(self.values['flights']),
                             np.flatnonzero(~isNight)),
                            (int(self.values['night']),
                             np.flatnonzero(isNight))):
            for minute in rng.choice(pool, count, replace=False):
                energy[minute] += 10**(self.values['loud'] / 10)
        return hours, 10 * np.log10(energy)

    def draw(self):
        hours, levels = self.day()
        self.periods = period_levels(hours, levels)
        self.lden = lden(self.periods['day'], self.periods['evening'],
                         self.periods['night'])
        self.statistics = percentile_levels(levels, (10, 50, 90))
        # Above the median by 10 dB: the traffic itself, which swings
        # with the hours, stays below.
        self.events = events(hours * 3600., levels,
                             self.statistics[50] + 10.)
        axes = self.axes
        axes.clear()
        axes.plot(hours, levels, color='0.35', linewidth=0.7)
        for start, stop, colour, label in ((7, 19, 'C1', 'day'),
                                           (19, 23, 'C4', 'evening'),
                                           (23, 24, 'C0', 'night'),
                                           (0, 7, 'C0', None)):
            axes.axvspan(start, stop, color=colour, alpha=0.12, label=label)
        for event in self.events:
            axes.plot(event['start'] / 3600., event['maximum'], 'v',
                      color='C3', markersize=5)
        axes.set_xlim(0, 24)
        axes.set_xticks(np.arange(0, 25, 3))
        axes.set_xlabel('Hour of the day')
        axes.set_ylabel('Level [dB]')
        axes.legend(loc='lower right', fontsize=8, ncol=3)
        axes.set_title(
            'L day %.1f, L evening %.1f, L night %.1f, L den %.1f dB;   '
            'L10 %.1f, L90 %.1f dB;   %d events' % (
                self.periods['day'], self.periods['evening'],
                self.periods['night'], self.lden, self.statistics[10],
                self.statistics[90], len(self.events)), fontsize=9)
