Material didático (em português)
================================

O subpacote ``pytta.edu`` reúne cálculos e demonstrações interativas para
as disciplinas de um curso de acústica. Cada módulo tem funções simples,
para usar em exercícios e relatórios, e janelas em que o estudante altera
um valor com um controle deslizante, vê o resultado e, em muitos casos,
também o ouve.

Como começar
------------

.. code-block:: python

    import pytta

    pytta.edu.set_language('pt')        # controles das janelas em português
    janela = pytta.edu.waves.StandingWaveDemo()

A janela abre com os gráficos, um controle deslizante para cada grandeza
e, quando há som, o botão "Tocar". Tudo o que a janela faz também pode ser
feito por código, o que serve para notebooks e roteiros:

.. code-block:: python

    janela.set('mode', 3)               # o mesmo que mover o controle
    janela.set(ends='closed-open', length=0.5)
    print(janela.frequency)             # frequência do modo, em Hz
    janela.play()                       # toca o som da demonstração

Os nomes dos controles no código e os valores passados a ``set`` ficam em
inglês, como no restante do PyTTa. A função ``set_language`` muda só o que
aparece na janela: o título, os controles, as opções, o botão de tocar, os
rótulos dos eixos e as legendas. As linhas de texto que um gráfico calcula
para o seu título continuam em inglês.

Módulos por disciplina
----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Disciplina
     - Módulo
     - Conteúdo
   * - Sinais e sistemas
     - ``pytta.edu.signals``
     - Amostragem e aliasing, quantização e dither, janelas e vazamento
       espectral, convolução passo a passo
   * - Fundamentos de acústica
     - ``pytta.edu.waves``
     - Ondas estacionárias em tubos, batimento, interferência de duas
       fontes, efeito Doppler, modos de uma sala retangular
   * - Psicoacústica
     - ``pytta.edu.listening``
     - Medição de limiares por escada adaptativa, função psicométrica,
       fundamental ausente, efeito de precedência
   * - Psicoacústica
     - ``pytta.edu.comparison``
     - Testes ABX e MUSHRA, com a estatística
   * - Acústica de salas
     - ``pytta.edu.roomdesign``
     - Tempo de reverberação por Sabine, Eyring e Arau-Puchades, com
       tabela de materiais
   * - Acústica de salas
     - ``pytta.edu.auralization``
     - Fontes-imagem em sala retangular e convolução, para ouvir a sala
   * - Controle de ruído
     - ``pytta.edu.insulation``
     - Isolamento previsto de paredes simples e duplas, com o Rw
   * - Controle de ruído
     - ``pytta.edu.mufflers``
     - Silenciadores reativos por matrizes de transferência
   * - Eletroacústica
     - ``pytta.edu.analogies``
     - Analogias elétricas, mecânicas e acústicas, com um solucionador de
       circuitos, a garrafa e o alto-falante
   * - Eletroacústica
     - ``pytta.edu.boxes``
     - Alto-falante em caixa selada ou dutada, pelos parâmetros
       Thiele-Small
   * - Eletroacústica
     - ``pytta.edu.arrays``
     - Diretividade de arranjos em linha, do pistão e de microfones de
       primeira ordem
   * - Vibrações
     - ``pytta.edu.vibration``
     - Isolamento de vibrações e absorvedor dinâmico
   * - Áudio e acústica musical
     - ``pytta.edu.synthesis``
     - Síntese aditiva, FM e corda dedilhada, reverberador, equalizador e
       compressor
   * - Acústica musical
     - ``pytta.edu.tuning``
     - Temperamentos, batimentos e inarmonicidade de cordas
   * - Normas
     - ``pytta.edu.steps``
     - Cálculos das normas mostrados passo a passo

Cálculo passo a passo
---------------------

As funções de ``pytta.edu.steps`` devolvem um cálculo de norma com tudo o
que há entre os dados e o resultado, para comparar com a conta feita à
mão:

.. code-block:: python

    passos = pytta.edu.steps.noise_dose([88., 70.], [240., 240.])
    print(passos)                       # todos os passos, numerados
    passos.values['NEN']                # o valor de um passo, pelo nome
    pytta.edu.steps.StepsViewer(passos) # janela que mostra um passo por vez

Roteiros de laboratório
-----------------------

A pasta ``examples/edu`` tem cinco notebooks, um por disciplina, com
explicação, demonstrações e exercícios de resposta conferida:

* ``01_sinais.ipynb``: amostragem, quantização, dither, janelas e
  convolução;
* ``02_salas.ipynb``: tempo de reverberação, auralização e modos da
  sala;
* ``03_eletroacustica.ipynb``: analogias eletroacústicas, o alto-falante
  como circuito, a caixa selada, o muffler e as cápsulas de microfone;
* ``04_controle_de_ruido.ipynb``: lei da massa, parede dupla, câmara de
  expansão, ressonadores, isolamento de vibrações e absorvedor dinâmico;
* ``05_psicoacustica.ipynb``: escada adaptativa, função psicométrica,
  testes ABX e MUSHRA, fundamental ausente e precedência;
* ``06_medicao.ipynb``: resposta impulsiva de uma sala com varredura,
  a placa de som descontada por uma medição em loopback, a distância
  medida com o som a partir de temperatura, umidade e pressão, e o
  tempo de reverberação. Roda com uma sala simulada ou com a placa de
  som.

Cada roteiro tem de seis a oito exercícios. As demonstrações aparecem
com controles deslizantes do próprio notebook, por
``pytta.edu.notebook.show``, quando o ``ipywidgets`` está instalado.

Em cada exercício o estudante troca ``...`` pelo seu cálculo e a função
``pytta.edu.check.check`` diz se a resposta está certa, alta ou baixa, com
uma dica e sem mostrar o valor esperado. Ao final, ``summary()`` conta os
acertos. Os roteiros rodam sem placa de som: onde há medição ou ouvinte,
usam sinais sintéticos e um ouvinte simulado.

Observações
-----------

As demonstrações são material de ensino. Um experimento de escuta para
pesquisa pede fones calibrados, sala silenciosa e um protocolo próprio, e
uma previsão de projeto pede os dados do produto que será instalado. Cada
módulo diz, na sua documentação em inglês, de onde vieram as fórmulas e o
que o modelo deixa de fora.

Para quem dá a aula
-------------------

``pytta.edu.labs`` gera o gabarito de um roteiro e corrige os notebooks
entregues pela turma, comparando as respostas com os valores do roteiro
do professor (alterar o valor esperado na célula não torna a resposta
certa)::

    python -m pytta.edu.labs solve 02_salas.ipynb gabarito.ipynb
    python -m pytta.edu.labs grade 02_salas.ipynb pasta_da_turma notas.csv

Corrigir um notebook executa o código que o aluno escreveu.
