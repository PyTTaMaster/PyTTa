# -*- coding: utf-8 -*-
"""
Language of the controls of the demonstration windows.

`set_language('pt')` shows the titles, the sliders, the choices, the play
button, the axis labels and the legends of the demonstrations in Brazilian
Portuguese. The names of the controls in the code, and the values given
to `set`, stay in English, and so do the lines of text that a plot
computes for its title.
"""

__all__ = ['set_language', 'get_language', 'translate']

_language = 'en'

_PT = {
    'Play': 'Tocar',
    # signals
    'Sampling and aliasing': 'Amostragem e aliasing',
    'Tone [Hz]': 'Tom [Hz]',
    'Sampling rate [Hz]': 'Taxa de amostragem [Hz]',
    'Quantization': 'Quantização',
    'Bits': 'Bits',
    'Level [dB re full scale]': 'Nível [dB re fundo de escala]',
    'Dither': 'Dither',
    'off': 'desligado',
    'on': 'ligado',
    'Windows and leakage': 'Janelas e vazamento espectral',
    'Distance from a line [lines]': 'Distância de uma linha [linhas]',
    'Window': 'Janela',
    'boxcar': 'retangular',
    'hann': 'Hann',
    'hamming': 'Hamming',
    'blackman': 'Blackman',
    'flattop': 'flat top',
    'Convolution, step by step': 'Convolução, passo a passo',
    'Output sample n': 'Amostra de saída n',
    'Impulse response': 'Resposta impulsiva',
    'decay': 'decaimento',
    'echo': 'eco',
    'average': 'média',
    # waves
    'Standing wave in a tube': 'Onda estacionária em um tubo',
    'Mode n': 'Modo n',
    'Length [m]': 'Comprimento [m]',
    'Instant [periods]': 'Instante [períodos]',
    'Ends': 'Extremidades',
    'closed-closed': 'fechado-fechado',
    'open-open': 'aberto-aberto',
    'closed-open': 'fechado-aberto',
    'Beats': 'Batimento',
    'First tone [Hz]': 'Primeiro tom [Hz]',
    'Second tone [Hz]': 'Segundo tom [Hz]',
    'Interference of two sources': 'Interferência de duas fontes',
    'Frequency [Hz]': 'Frequência [Hz]',
    'Spacing [m]': 'Espaçamento [m]',
    'Second source': 'Segunda fonte',
    'in phase': 'em fase',
    'inverted': 'invertida',
    'Doppler effect': 'Efeito Doppler',
    'Speed [m/s]': 'Velocidade [m/s]',
    'Modes of a rectangular room': 'Modos de uma sala retangular',
    'Mode number along x': 'Número do modo em x',
    'Mode number along y': 'Número do modo em y',
    'Length x [m]': 'Comprimento em x [m]',
    'Length y [m]': 'Comprimento em y [m]',
    # listening
    'The missing fundamental': 'A fundamental ausente',
    'Fundamental [Hz]': 'Fundamental [Hz]',
    'Lowest harmonic present': 'Harmônico mais baixo presente',
    'Precedence effect': 'Efeito de precedência',
    'Delay of the right channel [ms]': 'Atraso do canal direito [ms]',
    'Level of the right channel [dB]': 'Nível do canal direito [dB]',
    # room design and auralization
    'Reverberation time of a room': 'Tempo de reverberação de uma sala',
    'Width [m]': 'Largura [m]',
    'Height [m]': 'Altura [m]',
    'Target at 500 Hz [s]': 'Alvo em 500 Hz [s]',
    'Floor': 'Piso',
    'Ceiling': 'Teto',
    'Walls': 'Paredes',
    'resilient flooring on concrete': 'piso vinílico sobre concreto',
    'carpet on concrete': 'carpete sobre concreto',
    'hardwood floor': 'piso de madeira',
    'plaster, smooth, on lath': 'reboco liso',
    'gypsum board, 1/2 in.': 'placa de gesso, 12 mm',
    'mineral fibre ceiling tile': 'forro de fibra mineral',
    'brick, unglazed, painted': 'tijolo pintado',
    'fibreglass panels, 1.5 in.': 'painéis de lã de vidro, 38 mm',
    'Auralization of a rectangular room':
        'Auralização de uma sala retangular',
    'Absorption coefficient': 'Coeficiente de absorção',
    'Source to listener [m]': 'Distância da fonte ao ouvinte [m]',
    'Listen to': 'Ouvir',
    'room': 'sala',
    'dry': 'seco',
    # insulation
    'Sound insulation of a wall': 'Isolamento sonoro de uma parede',
    'First leaf [kg/m2]': 'Primeira folha [kg/m2]',
    'Second leaf [kg/m2]': 'Segunda folha [kg/m2]',
    'Its critical frequency [Hz]': 'Frequência crítica dela [Hz]',
    'Gap [mm]': 'Cavidade [mm]',
    'Loss factor': 'Fator de perda',
    'Wall': 'Parede',
    'single': 'simples',
    'double': 'dupla',
    # analogies and boxes
    'Acoustic impedance of a bottle': 'Impedância acústica de uma garrafa',
    'Volume [ml]': 'Volume [ml]',
    'Neck length [mm]': 'Comprimento do pescoço [mm]',
    'Neck radius [mm]': 'Raio do pescoço [mm]',
    'Electrodynamic loudspeaker': 'Alto-falante eletrodinâmico',
    'Force factor Bl [T m]': 'Fator de força Bl [T m]',
    'Moving mass [g]': 'Massa móvel [g]',
    'Compliance [mm/N]': 'Compliância [mm/N]',
    'Mechanical resistance [N s/m]': 'Resistência mecânica [N s/m]',
    'Coil resistance [ohm]': 'Resistência da bobina [ohm]',
    'Loudspeaker in a box': 'Alto-falante em caixa acústica',
    'Driver fs [Hz]': 'fs do alto-falante [Hz]',
    'Driver Qts': 'Qts do alto-falante',
    'Driver Vas [l]': 'Vas do alto-falante [l]',
    'Box volume [l]': 'Volume da caixa [l]',
    'Port tuning [Hz]': 'Sintonia do duto [Hz]',
    'Box': 'Caixa',
    'vented': 'dutada',
    'sealed': 'selada',
    # transducers
    'Muffler as an acoustic circuit': 'Muffler como circuito acústico',
    'Chamber volume [l]': 'Volume da câmara [l]',
    'Tube length [mm]': 'Comprimento dos tubos [mm]',
    'Tube radius [mm]': 'Raio dos tubos [mm]',
    'Response of microphone capsules': 'Resposta de cápsulas de microfone',
    'Diaphragm resonance [Hz]': 'Ressonância do diafragma [Hz]',
    'Quality factor of the diaphragm': 'Fator de qualidade do diafragma',
    'Capsule': 'Cápsula',
    'condenser': 'capacitivo',
    'dynamic': 'dinâmico',
    'pressure gradient': 'gradiente de pressão',
    # mufflers
    'Reactive silencers': 'Silenciadores reativos',
    'Chamber or tube length [mm]': 'Comprimento da câmara ou do tubo [mm]',
    'Area ratio of the chamber': 'Razão de áreas da câmara',
    'Resonator volume [ml]': 'Volume do ressonador [ml]',
    'Resonator neck length [mm]': 'Pescoço do ressonador [mm]',
    'Silencer': 'Silenciador',
    'expansion chamber': 'câmara de expansão',
    'Helmholtz resonator': 'ressonador de Helmholtz',
    'quarter-wave tube': 'tubo de quarto de onda',
    # arrays
    'Line array': 'Arranjo em linha',
    'Number of sources': 'Número de fontes',
    'Steering [degrees]': 'Direcionamento [graus]',
    'First-order microphone patterns':
        'Diagramas de microfones de primeira ordem',
    'Pressure part A': 'Parcela de pressão A',
    # vibration
    'Vibration isolation': 'Isolamento de vibrações',
    'Machine speed [rpm]': 'Rotação da máquina [rpm]',
    'Static deflection [mm]': 'Deflexão estática [mm]',
    'Damping ratio': 'Razão de amortecimento',
    'Dynamic vibration absorber': 'Absorvedor dinâmico de vibrações',
    'Mass ratio': 'Razão de massas',
    'Tuning': 'Sintonia',
    'Absorber damping': 'Amortecimento do absorvedor',
    'Set to': 'Ajustar para',
    'as on the sliders': 'como nos controles',
    'optimum': 'ótimo',
    # synthesis
    'Sound synthesis': 'Síntese sonora',
    'Pitch [Hz]': 'Altura [Hz]',
    'Brightness (FM index, or harmonics)':
        'Brilho (índice de FM, ou harmônicos)',
    'FM modulator over carrier': 'Moduladora sobre portadora (FM)',
    'Method': 'Método',
    'FM': 'FM',
    'additive': 'aditiva',
    'plucked string': 'corda dedilhada',
    'Audio effects': 'Efeitos de áudio',
    'Reverberation time [s]': 'Tempo de reverberação [s]',
    'Equalizer frequency [Hz]': 'Frequência do equalizador [Hz]',
    'Equalizer gain [dB]': 'Ganho do equalizador [dB]',
    'Compressor threshold [dB]': 'Limiar do compressor [dB]',
    'Compressor ratio': 'Razão do compressor',
    'Effect': 'Efeito',
    'reverberator': 'reverberador',
    'equalizer': 'equalizador',
    'compressor': 'compressor',
    'none': 'nenhum',
    # tuning
    'Tuning and temperaments': 'Afinação e temperamentos',
    'Tonic [Hz]': 'Tônica [Hz]',
    'Temperament': 'Temperamento',
    'Interval': 'Intervalo',
    'equal': 'igual',
    'Pythagorean': 'pitagórico',
    'just': 'justo',
    'meantone': 'mesotônico',
    'fifth': 'quinta',
    'major third': 'terça maior',
    'minor third': 'terça menor',
    'fourth': 'quarta',
    # axis labels and legends
    'Acoustic impedance [Pa s/m3]': 'Impedância acústica [Pa s/m3]',
    'Amplitude': 'Amplitude',
    'Cents from equal temperament': 'Cents em relação ao temperamento igual',
    'Cone velocity [mm/s] for 1 V': 'Velocidade do cone [mm/s] para 1 V',
    'Decay [dB]': 'Decaimento [dB]',
    'Displacement over static displacement':
        'Deslocamento sobre deslocamento estático',
    'Excursion [mm]': 'Excursão [mm]',
    'FFT line': 'Linha da FFT',
    'Frequency over natural frequency':
        'Frequência sobre frequência natural',
    'Level [dB re the tone]': 'Nível [dB re o tom]',
    'Level [dB]': 'Nível [dB]',
    'Level at 1 m, 2.83 V [dB]': 'Nível a 1 m, 2,83 V [dB]',
    'Octave band [Hz]': 'Banda de oitava [Hz]',
    'One-third octave band [Hz]': 'Banda de terço de oitava [Hz]',
    'Position [m]': 'Posição [m]',
    'Pressure at the outlet over the inlet [dB]':
        'Pressão na saída sobre a entrada [dB]',
    'Response [dB]': 'Resposta [dB]',
    'Sensitivity [dB re its highest value]':
        'Sensibilidade [dB re o valor máximo]',
    'Sound pressure': 'Pressão sonora',
    'Time [ms]': 'Tempo [ms]',
    'Time [s]': 'Tempo [s]',
    'Transmissibility': 'Transmissibilidade',
    'Transmission loss [dB]': 'Perda de transmissão [dB]',
    'imaginary part': 'parte imaginária',
    'real part': 'parte real',
    'left': 'esquerda',
    'right': 'direita',
    'mass law of the same mass': 'lei da massa para a mesma massa',
    'samples': 'amostras',
    'shifted reference curve': 'curva de referência deslocada',
    'structure alone': 'estrutura sozinha',
    'target, within 20 %': 'alvo, com 20 % de margem',
    'tone': 'tom',
    'wall': 'parede',
    'what the samples describe': 'o que as amostras descrevem',
    'with the absorber': 'com o absorvedor',
    'with the effect': 'com o efeito',
    '|Ze| [ohm]': '|Ze| [ohm]',
    'x(k) and h(n - k)': 'x(k) e h(n - k)',
}

#: Texts of the plots that are the same in every language: names of
#: people and symbols.
NEUTRAL = ('Sabine', 'Eyring', 'Arau-Puchades', 'x [m]', 'y [m]',
           'x(k) h(n - k)', 'y(n)')

_TABLES = {'en': {}, 'pt': _PT}


def set_language(language):
    """
    Set the language of the controls of the demonstration windows opened
    from now on: 'en' for English or 'pt' for Brazilian Portuguese.
    """
    global _language
    if language not in _TABLES:
        raise ValueError("The languages are %s." % sorted(_TABLES))
    _language = language


def get_language():
    """The language set with `set_language`."""
    return _language


def translate(text):
    """The text in the language set, or the text itself when it has no
    translation."""
    return _TABLES[_language].get(text, text)
