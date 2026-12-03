"""Figura-resumo físico × emulado: informação mútua (esquerda) e importância por permutação (direita), por classe.

Uma linha por conjunto de dados (v2 XRCE, v2 Zenoh, NetSecBed XRCE, NetSecBed Zenoh), com as classes alinhadas.
  - Esquerda: Jaccard do top 10 da MI (todas, sem tamanho e payload), de *_payload_resumo.csv (analisar.py --payload).
  - Direita: Spearman do aumento de log-loss ao permutar cada grupo de features (permutacao.py). A AP fica saturada
    em 1 e não entra. Payload em verde e payload + janela em roxo.
  - v2: o conjunto principal de cada coluna (payload na MI; payload + janela na permutação) também em D1 × D3
    (círculo vazado) e D2 × D3 (losango cinza, emulado × emulado). O NetSecBed não tem D3.
Ponto = média de 5 sementes; traço = mín–máx.

Uso: python -I figura.py resultados/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

R = Path(sys.argv[1])
ORANGE, BLUE, GREEN, PURPLE, GRAY = '#eb6834', '#2a78d6', '#1f9e6a', '#7a4fc4', '#8c8b85'
INK, INK2, GRID, AXIS, BG = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7', '#fcfcfb'
D12, D13, D23 = 'D1 × D2', 'D1 × D3', 'D2 × D3'
# série = (conjunto, par, cor, estilo); estilo: 'cheio', 'vazado' ou 'losango'
LINHAS = [
    ('v2_xrce', 'XRCE-DDS · 8 classes (v2)',
     [('todas', D12, ORANGE, 'cheio'), ('sem_tamanho', D12, BLUE, 'cheio'), ('payload', D12, GREEN, 'cheio'),
      ('payload', D13, GREEN, 'vazado'), ('payload', D23, GRAY, 'losango')],
     [('payload', D12, GREEN, 'cheio'), ('payload+janela', D12, PURPLE, 'cheio'),
      ('payload+janela', D13, PURPLE, 'vazado'), ('payload+janela', D23, GRAY, 'losango')]),
    ('v2_zenoh', 'Zenoh · 8 classes (v2)',
     [('todas', D12, ORANGE, 'cheio'), ('sem_tamanho', D12, BLUE, 'cheio'), ('payload', D12, GREEN, 'cheio'),
      ('payload', D13, GREEN, 'vazado'), ('payload', D23, GRAY, 'losango')],
     [('payload', D12, GREEN, 'cheio'), ('payload+janela', D12, PURPLE, 'cheio'),
      ('payload+janela', D13, PURPLE, 'vazado'), ('payload+janela', D23, GRAY, 'losango')]),
    ('nsb_xrce', 'XRCE-DDS · NetSecBed (sem D3)',
     [('todas', D12, ORANGE, 'cheio'), ('sem_tamanho', D12, BLUE, 'cheio'), ('payload', D12, GREEN, 'cheio')],
     [('payload', D12, GREEN, 'cheio'), ('payload+janela', D12, PURPLE, 'cheio')]),
    ('nsb_zenoh', 'Zenoh · NetSecBed (sem D3; azul e verde sem flags TCP)',
     [('todas', D12, ORANGE, 'cheio'), ('sem_tamanho_flags', D12, BLUE, 'cheio'),
      ('payload_sem_flags', D12, GREEN, 'cheio')],
     [('payload_sem_flags', D12, GREEN, 'cheio'), ('payload_sem_flags+janela', D12, PURPLE, 'cheio')]),
]


def deslocamentos(n, passo=0.15):
    return [passo * ((n - 1) / 2 - i) for i in range(n)]


def desenhar(ax, d, classes, y, cor, estilo, dy):
    d = d.reindex(classes)
    yy = [v + dy for v in y]
    ax.hlines(yy, d['min'], d['max'], color=cor, lw=1.8, alpha=0.4, zorder=2)
    kw = {'s': 34, 'zorder': 3, 'linewidth': 1.3}
    if estilo == 'vazado':
        ax.scatter(d['mean'], yy, facecolor=BG, edgecolor=cor, **kw)
    elif estilo == 'losango':
        ax.scatter(d['mean'], yy, marker='D', color=cor, edgecolor=BG, **{**kw, 's': 28})
    else:
        ax.scatter(d['mean'], yy, color=cor, edgecolor=BG, **kw)


def eixo(ax, classes, y, xlim, ticks, labels, mostrar_classes):
    ax.set_facecolor(BG)
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace('XRCE-', '').replace('Zenoh-', '') for c in classes] if mostrar_classes else [],
                       fontsize=9.5, color=INK)
    ax.set_xlim(*xlim); ax.set_ylim(-0.7, len(classes) - 0.3)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8.5, color=INK2)
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS); ax.tick_params(length=0)


fig, axes = plt.subplots(4, 2, figsize=(12.5, 19), dpi=160, gridspec_kw={'width_ratios': [1.15, 1]})
fig.patch.set_facecolor(BG)
for (ax_mi, ax_pm), (tag, titulo, series_mi, series_pm) in zip(axes, LINHAS):
    mi = pd.read_csv(R / f'{tag}_payload_resumo.csv')
    classes = sorted(mi['classe'].unique(), key=lambda c: (c != 'Benign', c))
    y = list(range(len(classes)))[::-1]

    acasos = {}
    for (conj, par, cor, estilo), dy in zip(series_mi, deslocamentos(len(series_mi))):
        d = mi[(mi['conjunto'] == conj) & (mi['par'] == par)].set_index('classe')
        desenhar(ax_mi, d.rename(columns={'jaccard_media': 'mean', 'jaccard_min': 'min', 'jaccard_max': 'max'}),
                 classes, y, cor, estilo, dy)
        if par == D12:
            acasos[cor] = d['acaso_media'].mean()
    for cor, v in acasos.items():
        ax_mi.axvline(v, ymax=0.97, color=cor, lw=1, ls=(0, (3, 3)), alpha=0.8, zorder=1)
    eixo(ax_mi, classes, y, (0, 1.04), [0, 0.25, 0.5, 0.75, 1], ['0', '0,25', '0,50', '0,75', '1'], True)
    ax_mi.set_title(f'{titulo}\nMI · Jaccard do top 10', fontsize=10.5, color=INK, loc='left')

    pm = pd.read_csv(R / f'{tag}_permutacao_comparacao.csv')
    pm = pm[pm['medida'] == 'aumento_ll']
    for (conj, par, cor, estilo), dy in zip(series_pm, deslocamentos(len(series_pm), 0.17)):
        d = pm[(pm['conjunto'] == conj) & (pm['par'] == par)].groupby('classe')['spearman'].agg(['mean', 'min', 'max'])
        desenhar(ax_pm, d, classes, y, cor, estilo, dy)
    ax_pm.axvline(0, ymax=0.97, color=INK2, lw=1, ls=(0, (3, 3)), alpha=0.8, zorder=1)
    eixo(ax_pm, classes, y, (-1, 1.04), [-1, -0.5, 0, 0.5, 1], ['−1', '−0,5', '0', '0,5', '1'], False)
    ax_pm.set_title('\nPermutação · Spearman da importância dos grupos', fontsize=10.5, color=INK, loc='left')

fig.suptitle('Importância das features por classe, físico (D1) × emulado (D2, D3)\n'
             'ponto = média de 5 sementes · traço = mín–máx · tracejado = esperado por acaso',
             x=0.02, ha='left', fontsize=12.5, color=INK, fontweight='bold')
leg = [Line2D([], [], marker='o', ls='', color=ORANGE, label='Todas as 57 features'),
       Line2D([], [], marker='o', ls='', color=BLUE, label='Sem as 15 de tamanho'),
       Line2D([], [], marker='o', ls='', color=GREEN, label='Payload (cabeçalho descontado)'),
       Line2D([], [], marker='o', ls='', color=PURPLE, label='Payload + janela (permutação)'),
       Line2D([], [], marker='o', ls='', color=INK2, label='cheio: D1 × D2'),
       Line2D([], [], marker='o', ls='', markerfacecolor=BG, markeredgecolor=INK2, label='vazado: D1 × D3 (100 nós)'),
       Line2D([], [], marker='D', ls='', color=GRAY, label='losango cinza: D2 × D3 (emulado × emulado)')]
fig.legend(handles=leg, loc='upper left', bbox_to_anchor=(0.015, 0.952), ncol=4, frameon=False, fontsize=9)
fig.text(0.02, 0.007,
         'MI: um-contra-resto no treino; acaso = Jaccard esperado entre top 10 sorteados, para D1 × D2 '
         '(todas e payload têm 57 features, e o tracejado verde cobre o laranja).\n'
         'Permutação: RF um-contra-resto (40 árvores, profundidade 8) no treino; na validação (blocos 2 e 12), embaralha '
         'grupos de features com |Spearman| ≥ 0,9, 10 repetições,\n'
         'e mede o aumento de log-loss; o Spearman compara a importância de todos os grupos entre os cenários '
         '(0 = sem relação). A AP satura em 1 e não é mostrada.\n'
         'v2: até 150 fluxos por bloco e classe. NetSecBed: 12 blocos por cenário (MI: até 1000 fluxos por classe; '
         'permutação: até 150 por bloco e classe); benigno do XRCE só .103/.105 em UDP 8888; DiscoveryPoison fora.',
         fontsize=7.2, color=INK2, va='bottom')
fig.subplots_adjust(top=0.905, bottom=0.068, left=0.12, right=0.98, hspace=0.36, wspace=0.08)
fig.savefig(R.parent / 'jaccard_D1xD2_quatro_conjuntos.png', facecolor=BG)
