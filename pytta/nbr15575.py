# -*- coding: utf-8 -*-
"""
Acoustic performance of dwellings, ABNT NBR 15575:2013.

The Brazilian performance standard rates the sound insulation of a dwelling
measured in the field in three levels: minimum (M), which is mandatory,
intermediate (I) and superior (S). This module gives the level reached by:

    * the weighted standardized level difference DnT,w of walls and floors
      between rooms (Part 4, Table 18 and Table F.10; Part 3, Table 7 and
      Table E.2);
    * the weighted standardized impact sound pressure level L'nT,w of
      floors and of roofs of collective use (Part 3, Table 6 and Table E.1;
      Part 5, Table 6 and Table I.6);
    * the weighted standardized level difference at 2 m, D2m,nT,w, of the
      facade, and of the facade with the roof in houses, of a bedroom, by
      noise class of the site (Part 4, Table 17 and Table F.9; Part 5,
      Table 5 and Table I.5).

The single numbers come from the field measurements (ISO 16283, formerly
ISO 140-4, -5 and -7) rated by ISO 717.

The tables were read in the 2013 edition of Parts 3, 4 and 5. The standard
was amended in 2021, and that text was not at hand, so the values should be
checked against the edition in force before they go in a report. The
reference values for laboratory tests (Rw, Annex F of Part 4) and the
simplified field method (ISO 10052) are not covered.

Available functions:

    >>> pytta.nbr15575.AIRBORNE, pytta.nbr15575.IMPACT, pytta.nbr15575.FACADE
    >>> pytta.nbr15575.airborne_level(DnTw, element)
    >>> pytta.nbr15575.impact_level(LnTw, element)
    >>> pytta.nbr15575.facade_level(D2mnTw, noiseClass)
"""

__all__ = ['AIRBORNE', 'IMPACT', 'FACADE', 'airborne_level', 'impact_level',
           'facade_level']

#: Lowest DnT,w, in dB, of the levels M, I and S for each element.
AIRBORNE = {
    # Part 4, Tables 18 and F.10: walls
    'wall_between_units': (40, 45, 50),
    'wall_between_units_bedroom': (45, 50, 55),
    'wall_bedroom_to_circulation': (40, 45, 50),
    'wall_living_to_circulation': (30, 35, 40),
    'wall_to_collective_use': (45, 50, 55),
    'walls_and_doors_across_hall': (40, 45, 50),
    # Part 3, Tables 7 and E.2: floors
    'floor_between_units_bedroom': (45, 50, 55),
    'floor_to_circulation': (40, 45, 50),
    'floor_to_collective_use': (45, 50, 55),
}

#: Highest L'nT,w, in dB, of the levels M, I and S for each element.
IMPACT = {
    # Part 3, Tables 6 and E.1
    'floor_between_units': (80, 65, 55),
    'floor_of_collective_use': (55, 50, 45),
    # Part 5, Tables 6 and I.6
    'roof_of_collective_use': (55, 50, 45),
}

#: Lowest D2m,nT,w, in dB, of the levels M, I and S for each noise class.
FACADE = {
    'I': (20, 25, 30),      # far from sources of intense noise
    'II': (25, 30, 35),     # neither class I nor class III
    'III': (30, 35, 40),    # intense noise of transport and other sources
}

_ELEMENTS = {
    'wall_between_units': 'wall between dwellings, with no bedroom on '
                          'either side',
    'wall_between_units_bedroom': 'wall between dwellings, with a bedroom '
                                  'on at least one side',
    'wall_bedroom_to_circulation': 'blind wall between a bedroom and a '
                                   'common area of occasional transit '
                                   '(corridor, stairs)',
    'wall_living_to_circulation': 'blind wall between a living room or '
                                  'kitchen and a common area of occasional '
                                  'transit',
    'wall_to_collective_use': 'blind wall between a dwelling and a common '
                              'area of collective use (leisure, sports, '
                              'collective kitchen or laundry)',
    'walls_and_doors_across_hall': 'walls and doors of two dwellings '
                                   'separated by the hall, measured between '
                                   'the dwellings',
    'floor_between_units_bedroom': 'floor between dwellings, with a bedroom '
                                   'on one side',
    'floor_to_circulation': 'floor between a dwelling and a common area of '
                            'occasional transit',
    'floor_to_collective_use': 'floor between a dwelling and a common area '
                               'of collective use',
    'floor_between_units': 'floor between dwellings on different storeys',
    'floor_of_collective_use': 'floor of an area of collective use above a '
                               'dwelling',
    'roof_of_collective_use': 'accessible roof of collective use',
}


def _limits(table, key, name):
    try:
        return table[key]
    except KeyError:
        options = '\n'.join("    '%s': %s" % (k, _ELEMENTS.get(k, ''))
                            for k in table)
        raise ValueError("Unknown %s %r. The options are:\n%s"
                         % (name, key, options)) from None


def airborne_level(DnTw, element):
    """
    Performance level of the airborne sound insulation between rooms.

    Parameters (default), (type):
    ------------------------------

        * DnTw (), (float):
            weighted standardized level difference DnT,w, in dB;

        * element (), (str):
            a key of `AIRBORNE`: 'wall_between_units',
            'wall_between_units_bedroom', 'wall_bedroom_to_circulation',
            'wall_living_to_circulation', 'wall_to_collective_use',
            'walls_and_doors_across_hall', 'floor_between_units_bedroom',
            'floor_to_circulation' or 'floor_to_collective_use';

    Return (type):
    --------------

        * level (str | None):
            'S', 'I' or 'M', and None when the minimum is not met.
    """
    M, I, S = _limits(AIRBORNE, element, 'element')
    if DnTw >= S:
        return 'S'
    if DnTw >= I:
        return 'I'
    return 'M' if DnTw >= M else None


def impact_level(LnTw, element):
    """
    Performance level of the impact sound insulation.

    Parameters (default), (type):
    ------------------------------

        * LnTw (), (float):
            weighted standardized impact sound pressure level L'nT,w, in
            dB. The lower, the better;

        * element (), (str):
            a key of `IMPACT`: 'floor_between_units',
            'floor_of_collective_use' or 'roof_of_collective_use';

    Return (type):
    --------------

        * level (str | None):
            'S', 'I' or 'M', and None when the minimum is not met.
    """
    M, I, S = _limits(IMPACT, element, 'element')
    if LnTw <= S:
        return 'S'
    if LnTw <= I:
        return 'I'
    return 'M' if LnTw <= M else None


def facade_level(D2mnTw, noiseClass):
    """
    Performance level of the external envelope of a bedroom: the facade,
    and the facade with the roof in houses.

    Living rooms, kitchens, laundries and bathrooms have no requirement.
    Near airports, stadiums, highways and railways the standard asks for
    a specific study.

    Parameters (default), (type):
    ------------------------------

        * D2mnTw (), (float):
            weighted standardized level difference at 2 m from the
            facade, D2m,nT,w, in dB;

        * noiseClass (), (str | int):
            noise class of the site: 'I' or 1, far from sources of
            intense noise; 'III' or 3, subject to intense noise of
            transport and other sources; 'II' or 2, neither of them;

    Return (type):
    --------------

        * level (str | None):
            'S', 'I' or 'M', and None when the minimum is not met.
    """
    key = {1: 'I', 2: 'II', 3: 'III'}.get(noiseClass, noiseClass)
    if key not in FACADE:
        raise ValueError("'noiseClass' is 'I', 'II' or 'III'.")
    M, I, S = FACADE[key]
    if D2mnTw >= S:
        return 'S'
    if D2mnTw >= I:
        return 'I'
    return 'M' if D2mnTw >= M else None
