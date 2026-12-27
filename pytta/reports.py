# -*- coding: utf-8 -*-
"""
Test reports of sound insulation measured in the field, ISO 16283-1.

The standard asks for the results in a table and in a graph with fixed
dimensions, and lists what a test report has to state. This module draws
the graph to scale and writes the report, as a PDF file or as an HTML
page:

    * the graph has 5 mm for each one-third octave band and 20 mm for each
      10 dB (Clause 12), so that curves from different reports can be laid
      over each other;
    * the values are given to one decimal place, and the bands whose
      result is a limit of the measurement, because of the background
      noise, are written as "≥" (Clause 14, item i);
    * the report is refused while an item of Clause 14 is missing.

The graph keeps its dimensions when the PDF is printed at 100 %, without
"fit to page", and when the HTML page is printed without scaling.

The clauses were read in BS EN ISO 16283-1:2014. The form of its Annex B
is recommended and not required: the layout here has the same content in
another arrangement. The uncertainty of Clause 13 (ISO 12999-1) is given
by the user.

Available functions:

    >>> pytta.reports.REQUIRED
    >>> pytta.reports.insulation_graph(bands, values)
    >>> pytta.reports.insulation_report(fileName, bands, values, info)
"""

import base64
import html
import io

import numpy as np


__all__ = ['REQUIRED', 'insulation_graph', 'insulation_report']

#: Items of Clause 14 that `info` has to hold, with their description.
REQUIRED = {
    'client': 'name and address of the organization or person who '
              'commissioned the test (item c)',
    'laboratory': 'name of the organization that performed the '
                  'measurements (item b)',
    'date': 'date of the test (item d)',
    'construction': 'description and identification of the building '
                    'construction and of the test arrangement (item e)',
    'sourceVolume': 'volume of the source room, in m3 (item f)',
    'receivingVolume': 'volume of the receiving room, in m3 (item f)',
    'procedure': 'brief description of the test procedure and of the '
                 'equipment, and which rooms used the low-frequency '
                 'procedure (item h)',
}

_MM = 1 / 25.4      # inches in a millimetre
_QUANTITY = {'DnT': ('Standardized level difference', "D_nT", 'DnT'),
             'R': ('Apparent sound reduction index', "R'", "R'")}


def _label(frequency):
    return ('%g' % frequency) if frequency < 1000 \
        else ('%gk' % (frequency / 1000))


def insulation_graph(bands, values, quantity='DnT', reference=None,
                     yLimits=None, figure=None, origin=(25., 20.)):
    """
    Graph of DnT or R' over frequency with the dimensions of Clause 12:
    5 mm for each one-third octave band and 20 mm for each 10 dB.

    Parameters (default), (type):
    ------------------------------

        * bands (), (array-like):
            centre frequencies of the one-third octave bands, in Hz, in
            rising order with no band missing;

        * values (), (array-like):
            DnT or R' of each band, in dB;

        * quantity ('DnT'), (str):
            'DnT' or 'R', for the label of the vertical axis;

        * reference (None), (array-like):
            a second curve, e.g. the shifted reference curve of
            ISO 717-1, drawn dashed. nan where it has no value;

        * yLimits (None), (tuple):
            lowest and highest level of the vertical axis, in dB. None
            takes the multiples of 10 dB around the values;

        * figure (None), (matplotlib Figure):
            figure to draw on, where the graph is placed with its lower
            left corner at `origin`. None creates one that fits the
            graph;

        * origin ((25., 20.)), (tuple):
            position of the lower left corner of the graph in the
            figure, in mm;

    Return (type):
    --------------

        * figure (matplotlib Figure):
            the figure;

        * ax (matplotlib Axes):
            the axes of the graph, whose width is 5 mm times the number
            of bands minus one and whose height is 2 mm for each dB.
    """
    import matplotlib.pyplot as plt
    bands = np.asarray(bands, dtype=float)
    values = np.asarray(values, dtype=float)
    if bands.ndim != 1 or bands.shape != values.shape or bands.size < 2:
        raise ValueError("One value is needed for each band, at least two.")
    steps = np.log2(bands[1:] / bands[:-1]) * 3
    if np.any(np.abs(steps - 1) > 0.15):
        raise ValueError("The bands must be consecutive one-third octave "
                         "bands.")
    if quantity not in _QUANTITY:
        raise ValueError("'quantity' is 'DnT' or 'R'.")
    shown = values[np.isfinite(values)]
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        shown = np.r_[shown, reference[np.isfinite(reference)]]
    if yLimits is None:
        yLimits = (10 * np.floor(np.min(shown) / 10),
                   10 * np.ceil(np.max(shown) / 10))
        if yLimits[1] == yLimits[0]:
            yLimits = (yLimits[0], yLimits[0] + 10)
    width = 5. * (bands.size - 1)               # mm
    height = 2. * (yLimits[1] - yLimits[0])     # mm
    if figure is None:
        figure = plt.figure(figsize=((origin[0] + width + 10) * _MM,
                                     (origin[1] + height + 10) * _MM))
    figureWidth, figureHeight = figure.get_size_inches() / _MM
    ax = figure.add_axes([origin[0] / figureWidth, origin[1] / figureHeight,
                          width / figureWidth, height / figureHeight])
    index = np.arange(bands.size)
    ax.plot(index, values, color='black', marker='o', markersize=3,
            linewidth=1.0)
    if reference is not None:
        ax.plot(index, reference, color='black', linestyle='--',
                linewidth=0.8)
    ax.set_xlim(0, bands.size - 1)
    ax.set_ylim(*yLimits)
    ax.set_xticks(index)
    ax.set_xticklabels([_label(f) if k % 3 == bands.size % 3 - 1 % 3
                        or bands.size < 8 else ''
                        for k, f in enumerate(bands)], fontsize=7)
    ax.set_yticks(np.arange(yLimits[0], yLimits[1] + 1, 10))
    ax.tick_params(labelsize=7)
    ax.grid(True, linewidth=0.3, color='0.6')
    ax.set_xlabel('Frequency, f [Hz]', fontsize=8)
    ax.set_ylabel('%s, %s [dB]' % (_QUANTITY[quantity][0],
                                   _QUANTITY[quantity][2]), fontsize=8)
    return figure, ax


def _check(info):
    missing = [key for key in REQUIRED
               if info.get(key) in (None, '')]
    if missing:
        raise ValueError(
            "The test report of ISO 16283-1, Clause 14, needs:\n"
            + '\n'.join("    '%s': %s" % (key, REQUIRED[key])
                        for key in missing))


def _rows(bands, values, atLimit):
    rows = []
    for band, value, limit in zip(bands, values, atLimit):
        text = '' if not np.isfinite(value) else \
            ('≥ ' if limit else '') + '%.1f' % (np.floor(value * 10 + 0.5)
                                                / 10)
        rows.append((_label(band), text))
    return rows


def _lines(info, quantity, singleNumber, uncertainty):
    name, _, symbol = _QUANTITY[quantity]
    lines = [('Standard', 'ISO 16283-1:2014, field measurement of airborne '
                          'sound insulation'),
             ('Client', info['client']),
             ('Measured by', info['laboratory']),
             ('Date of the test', info['date']),
             ('Construction and test arrangement', info['construction']),
             ('Volume of the source room', '%g m3' % info['sourceVolume']),
             ('Volume of the receiving room',
              '%g m3' % info['receivingVolume'])]
    if info.get('area') not in (None, ''):
        lines.append(('Area of the separating element',
                      '%g m2' % info['area']))
    lines.append(('Procedure and equipment', info['procedure']))
    if singleNumber:
        text = '%s, evaluated by ISO 717-1 from results obtained by a ' \
               'field method' % singleNumber
        if uncertainty:
            text += ', with an uncertainty of %s' % uncertainty
        lines.append(('Single-number rating', text))
    return lines


def insulation_report(fileName, bands, values, info, quantity='DnT',
                      atLimit=None, singleNumber=None, uncertainty=None,
                      reference=None):
    """
    Write the test report of a field measurement of airborne sound
    insulation, with the content of ISO 16283-1:2014, Clause 14.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            path of the report. The ending decides its kind: '.pdf' for
            an A4 page, '.html' or '.htm' for a page with the graph
            embedded;

        * bands (), (array-like):
            centre frequencies of the one-third octave bands, in Hz;

        * values (), (array-like):
            DnT or R' of each band, in dB;

        * info (), (dict):
            the items of `REQUIRED`: 'client', 'laboratory', 'date',
            'construction', 'sourceVolume', 'receivingVolume' and
            'procedure'. 'area', the area of the separating element in
            m2, is needed with R'. A missing item raises an error that
            names it;

        * quantity ('DnT'), (str):
            'DnT' or 'R';

        * atLimit (None), (array-like of bool):
            True for the bands whose value is a limit of the
            measurement, which are written with "≥", e.g. the flags of
            `pytta.iso16283.background_correction`;

        * singleNumber (None), (str):
            the single-number rating as it is to be written, e.g.
            "DnT,w (C; Ctr) = 52 (-1; -5) dB", from `pytta.iso717`;

        * uncertainty (None), (str):
            the uncertainty of the single-number rating, as it is to be
            written;

        * reference (None), (array-like):
            a second curve for the graph, e.g. the shifted reference
            curve.

    Return (type):
    --------------

        * fileName (str):
            the path that was written.
    """
    import matplotlib.pyplot as plt
    bands = np.asarray(bands, dtype=float)
    values = np.asarray(values, dtype=float)
    _check(info)
    if quantity == 'R' and info.get('area') in (None, ''):
        raise ValueError("A report of R' needs 'area', the area of the "
                         "separating element in m2 (item f).")
    atLimit = np.zeros(bands.size, dtype=bool) if atLimit is None \
        else np.asarray(atLimit, dtype=bool)
    if atLimit.shape != bands.shape:
        raise ValueError("One flag of 'atLimit' is needed for each band.")
    rows = _rows(bands, values, atLimit)
    lines = _lines(info, quantity, singleNumber, uncertainty)
    title = '%s according to ISO 16283-1' % _QUANTITY[quantity][0]
    note = '≥: limit of the measurement, set by the background noise.' \
        if np.any(atLimit) else ''
    ending = str(fileName).lower().rsplit('.', 1)[-1]

    if ending == 'pdf':
        figure = plt.figure(figsize=(210 * _MM, 297 * _MM))
        figure.text(20 / 210, 280 / 297, title, fontsize=13, weight='bold')
        y = 270.
        for label, text in lines:
            figure.text(20 / 210, y / 297, label + ':', fontsize=8,
                        weight='bold', va='top')
            wrapped = _wrap(str(text), 68)
            figure.text(88 / 210, y / 297, '\n'.join(wrapped), fontsize=8,
                        va='top')
            y -= 4.2 * len(wrapped) + 1.5
        insulation_graph(bands, values, quantity, reference, figure=figure,
                         origin=(75., 30.))
        figure.text(20 / 210, 150 / 297, 'Frequency', fontsize=8,
                    weight='bold')
        figure.text(42 / 210, 150 / 297, _QUANTITY[quantity][2] + ' [dB]',
                    fontsize=8, weight='bold')
        for k, (band, text) in enumerate(rows):
            figure.text(20 / 210, (145 - 4.6 * k) / 297, band + ' Hz',
                        fontsize=8)
            figure.text(42 / 210, (145 - 4.6 * k) / 297, text, fontsize=8)
        if note:
            figure.text(20 / 210, 18 / 297, note, fontsize=7)
        figure.savefig(fileName, format='pdf')
        plt.close(figure)
    elif ending in ('html', 'htm'):
        figure, _ = insulation_graph(bands, values, quantity, reference)
        buffer = io.BytesIO()
        figure.savefig(buffer, format='svg')
        plt.close(figure)
        graph = base64.b64encode(buffer.getvalue()).decode('ascii')
        width, height = figure.get_size_inches() / _MM
        with open(fileName, 'w', encoding='utf-8') as file:
            file.write(
                '<!DOCTYPE html>\n<html lang="en"><head>'
                '<meta charset="utf-8"><title>%s</title>\n'
                '<style>body{font-family:sans-serif;font-size:10pt;'
                'margin:15mm}th{text-align:left;padding-right:6mm;'
                'vertical-align:top}td{vertical-align:top}'
                '.values td,.values th{padding:0 5mm 0 0}</style>'
                '</head><body>\n<h1>%s</h1>\n<table>\n'
                % (html.escape(title), html.escape(title)))
            for label, text in lines:
                file.write('<tr><th>%s</th><td>%s</td></tr>\n'
                           % (html.escape(label), html.escape(str(text))))
            file.write('</table>\n<table class="values">\n<tr>'
                       '<th>Frequency [Hz]</th><th>%s [dB]</th></tr>\n'
                       % html.escape(_QUANTITY[quantity][2]))
            for band, text in rows:
                file.write('<tr><td>%s</td><td>%s</td></tr>\n'
                           % (html.escape(band), html.escape(text)))
            file.write('</table>\n')
            if note:
                file.write('<p>%s</p>\n' % html.escape(note))
            file.write('<img alt="%s over frequency" style="width:%.2fmm;'
                       'height:%.2fmm" src="data:image/svg+xml;base64,%s">'
                       '\n</body></html>\n'
                       % (html.escape(_QUANTITY[quantity][2]), width,
                          height, graph))
    else:
        raise ValueError("The file name must end in '.pdf', '.html' or "
                         "'.htm'.")
    return fileName


def _wrap(text, width):
    words, lines, line = text.split(), [], ''
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = (line + ' ' + word).strip()
    return lines + [line] if line or not lines else lines
