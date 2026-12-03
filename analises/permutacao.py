"""Importância por permutação, por classe, com o conjunto payload (e payload + janela), em vários cenários.

Mesmo desenho das células "Arthur v2 · 2" do notebook (notebook/celulas_v2.py), só trocando as features:
  - para cada cenário e classe, um Random Forest um-contra-resto (40 árvores, profundidade 8,
    class_weight='balanced_subsample') treinado nos blocos de treino (1, 3, 5, 6, 7, 8, 10) da amostra v2;
  - permutação na validação (blocos 2 e 12), por grupos de features com |Spearman| >= 0,9 (calculados no treino
    de todos os cenários juntos, para serem os mesmos em todos), com 10 repetições;
  - duas medidas: queda de average precision (AP, a do plano) e aumento de log-loss, que não satura quando a
    AP de base é 1;
  - um grupo é "significativo" se a queda média passa de 2 desvios-padrão (e é positiva).
Comparação entre cenários, por classe: Spearman das quedas médias de todos os grupos e Jaccard do top 10 dos
grupos significativos.

Modo nsb (NetSecBed): os mesmos 12 blocos de classificar.py --modo nsb (uma rodada de cada ataque por bloco),
regras do LEIA-ME do NetSecBed (filtrar_nsb) e até 150 fluxos por (bloco, classe); conjuntos payload e, no Zenoh, payload_sem_flags. Com
--janela, também os mesmos conjuntos + janela (janela.py sobre os CSVs limpos do NetSecBed).

Uso: python -I permutacao.py SAIDA_DIR --protocolo xrce amostra_D1.csv amostra_D2.csv amostra_D3.csv
     python -I permutacao.py SAIDA_DIR --modo nsb --protocolo zenoh nsb_zenoh_D1.csv nsb_zenoh_D2.csv
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, log_loss

from analisar import FEATURE, TARGET, TREINO, adicionar_payload, conjuntos
from classificar import amostra_nsb, blocos_nsb

VALIDACAO = [2, 12]
LIMIAR_RHO = 0.9
N_REPETICOES = 10
EPS = 1e-9  # abaixo disso, a queda é ruído de ponto flutuante (ver limpar)


def grupos(x, limiar=LIMIAR_RHO):
    rho = x.corr(method='spearman').abs().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(rho, 1.0)
    rotulos = fcluster(linkage(squareform(1 - rho, checks=False), method='average'),
                       t=1 - limiar, criterion='distance')
    out = {}
    for g in np.unique(rotulos):
        cols = sorted(x.columns[rotulos == g])
        out[cols[0] if len(cols) == 1 else f'{cols[0]} (+{len(cols) - 1})'] = cols
    return out


def ler_x(df, cols, med):
    return df[cols].replace([np.inf, -np.inf], np.nan).fillna(med)


def permutar(model, x, y, gs, rng):
    p = model.predict_proba(x)[:, 1]
    ap0, ll0 = average_precision_score(y, p), log_loss(y, p, labels=[0, 1])
    rows = []
    for nome, cols in gs.items():
        d_ap, d_ll = [], []
        for _ in range(N_REPETICOES):
            xp = x.copy()
            xp[cols] = xp[cols].to_numpy()[rng.permutation(len(xp))]
            pp = model.predict_proba(xp)[:, 1]
            d_ap.append(ap0 - average_precision_score(y, pp))
            d_ll.append(log_loss(y, pp, labels=[0, 1]) - ll0)
        rows.append({'grupo': nome, 'n_features': len(cols),
                     'queda_ap': np.mean(d_ap), 'queda_ap_dp': np.std(d_ap),
                     'aumento_ll': np.mean(d_ll), 'aumento_ll_dp': np.std(d_ll)})
    return ap0, ll0, pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser()
    p.add_argument('saida'); p.add_argument('amostras', nargs='*', help='uma por cenário (dispensável com --so-comparar)')
    p.add_argument('--protocolo', choices=['xrce', 'zenoh'], required=True)
    p.add_argument('--modo', choices=['v2', 'nsb'], default='v2')
    p.add_argument('--janela', action='store_true',
                   help='modo nsb: acrescenta os conjuntos com as features de janela (janela_<amostra>.csv); '
                        'na v2 elas sempre entram')
    p.add_argument('--sementes', default='20261117,20261118,20261119,20261120,20261121')
    p.add_argument('--so-comparar', action='store_true',
                   help='não roda a permutação: relê {tag}_grupos.csv e {tag}_base.csv e refaz só a comparação')
    a = p.parse_args()
    seeds = [int(s) for s in a.sementes.split(',')]
    if a.so_comparar:
        out = Path(a.saida); tag = f'{a.modo}_{a.protocolo}_permutacao'
        perm = pd.read_csv(out / f'{tag}_grupos.csv')
        perm = perm.drop(columns=[c for c in ('sig_ap', 'sig_ll') if c in perm.columns])
        bases = pd.read_csv(out / f'{tag}_base.csv')
        finalizar(perm, bases, sorted(perm['cenario'].unique()), out, tag)
        return

    dados = {}
    for path in a.amostras:
        df, plcols = adicionar_payload(pd.read_csv(path, low_memory=False))
        if a.modo == 'v2' or a.janela:
            jan = pd.read_csv(Path(path).with_name('janela_' + Path(path).name))
            df = df.merge(jan, on='linha_csv', how='left', validate='one_to_one')
        if a.modo == 'nsb':
            df = blocos_nsb(df)[0]
        dados[df['cenario'].iloc[0]] = df
    cenarios = sorted(dados)
    features = [c for c in dados[cenarios[0]].columns if FEATURE.fullmatch(c)]
    todos = conjuntos(features, plcols)
    if a.modo == 'nsb':
        sets = {'payload': todos['payload']}
        if a.protocolo == 'zenoh':
            sets['payload_sem_flags'] = todos['payload_sem_flags']
        if a.janela:
            jcols = [c for c in dados[cenarios[0]].columns if c.startswith('jan')]
            sets.update({f'{n}+janela': cols + jcols for n, cols in list(sets.items())})
    else:
        jcols = [c for c in dados[cenarios[0]].columns if c.startswith('jan')]
        sets = {'payload': todos['payload'], 'payload+janela': todos['payload'] + jcols}
    classes = sorted(dados[cenarios[0]][TARGET].unique())

    perm, bases, grupos_out = [], [], []
    for nome, cols in sets.items():
        for seed in seeds:
            part = {}
            for d in cenarios:
                if a.modo == 'nsb':
                    s = amostra_nsb(dados[d], a.protocolo, seed, blocos=TREINO + VALIDACAO)
                else:
                    s = dados[d][dados[d][f's_{seed}']]
                part[d] = (s[s['bloco'].isin(TREINO)], s[s['bloco'].isin(VALIDACAO)])
            treino_todos = pd.concat([part[d][0] for d in cenarios])
            gs = grupos(ler_x(treino_todos, cols, treino_todos[cols].median()))
            grupos_out += [{'conjunto': nome, 'semente': seed, 'grupo': g, 'feature': f}
                           for g, fs in gs.items() for f in fs]
            for d in cenarios:
                tr, va = part[d]
                med = tr[cols].replace([np.inf, -np.inf], np.nan).median().fillna(0)
                xt, xv = ler_x(tr, cols, med), ler_x(va, cols, med)
                for c in classes:
                    yt, yv = tr[TARGET].eq(c).astype(int), va[TARGET].eq(c).astype(int)
                    if yt.nunique() < 2 or yv.nunique() < 2:
                        continue
                    model = RandomForestClassifier(n_estimators=40, max_depth=8, class_weight='balanced_subsample',
                                                   random_state=seed, n_jobs=-1).fit(xt, yt)
                    ap0, ll0, tab = permutar(model, xv, yv, gs, np.random.default_rng(seed))
                    bases.append({'conjunto': nome, 'semente': seed, 'cenario': d, 'classe': c, 'ap_base': ap0,
                                  'll_base': ll0, 'n_grupos': len(gs), 'n_pos_treino': int(yt.sum()),
                                  'n_pos_validacao': int(yv.sum())})
                    perm.append(tab.assign(conjunto=nome, semente=seed, cenario=d, classe=c))
            print(f'{nome} · semente {seed}: {len(gs)} grupos', flush=True)

    perm = pd.concat(perm, ignore_index=True)
    bases = pd.DataFrame(bases)
    out = Path(a.saida); out.mkdir(parents=True, exist_ok=True)
    tag = f'{a.modo}_{a.protocolo}_permutacao'
    bases.to_csv(out / f'{tag}_base.csv', index=False)
    pd.DataFrame(grupos_out).to_csv(out / f'{tag}_composicao_grupos.csv', index=False)
    finalizar(perm, bases, cenarios, out, tag)


def limpar(perm):
    """Zera o ruído de ponto flutuante e marca os grupos significativos.

    O predict_proba do RF com n_jobs=-1 soma as árvores em ordem variável, então um grupo sem efeito pode sair com
    queda de ±1e-16. Isso desempata ao acaso os grupos de efeito nulo (metade ou mais) no Spearman e pode marcar como
    significativo um grupo sem efeito. Abaixo de EPS, o valor vira 0.
    """
    perm = perm.copy()
    for c in ('queda_ap', 'queda_ap_dp', 'aumento_ll', 'aumento_ll_dp'):
        perm[c] = perm[c].where(perm[c].abs() >= EPS, 0.0)
    perm['sig_ap'] = perm['queda_ap'].gt(2 * perm['queda_ap_dp']) & perm['queda_ap'].gt(0)
    perm['sig_ll'] = perm['aumento_ll'].gt(2 * perm['aumento_ll_dp']) & perm['aumento_ll'].gt(0)
    return perm


def comparar(perm, cenarios):
    comp = []
    for (nome, seed, c), f in perm.groupby(['conjunto', 'semente', 'classe']):
        for medida, sig in (('queda_ap', 'sig_ap'), ('aumento_ll', 'sig_ll')):
            score = f.pivot(index='grupo', columns='cenario', values=medida)
            keep = f.pivot(index='grupo', columns='cenario', values=sig).fillna(False).astype(bool)
            for d1, d2 in combinations(cenarios, 2):
                if not {d1, d2}.issubset(score.columns):
                    continue
                tops = [set(score[d][keep[d]].nlargest(10).index) for d in (d1, d2)]
                u = tops[0] | tops[1]
                ok = score[d1].nunique() > 1 and score[d2].nunique() > 1
                comp.append({'conjunto': nome, 'semente': seed, 'classe': c, 'medida': medida, 'par': f'{d1} × {d2}',
                             'n_sig_1': len(tops[0]), 'n_sig_2': len(tops[1]),
                             'jaccard_sig_top10': len(tops[0] & tops[1]) / len(u) if u else np.nan,
                             'spearman': spearmanr(score[d1], score[d2]).statistic if ok else np.nan})
    return pd.DataFrame(comp)


def finalizar(perm, bases, cenarios, out, tag):
    perm = limpar(perm)
    comp = comparar(perm, cenarios)
    perm.to_csv(out / f'{tag}_grupos.csv', index=False)
    comp.to_csv(out / f'{tag}_comparacao.csv', index=False)

    pd.set_option('display.width', 250)
    print(f'\n=== {tag}: AP de base (média das sementes) ===')
    print(bases.groupby(['conjunto', 'classe', 'cenario'])['ap_base'].mean().unstack([0, 2]).round(3).to_string())
    n_sig = perm.groupby(['conjunto', 'semente', 'cenario', 'classe'])[['sig_ap', 'sig_ll']].sum()
    print(f'\n=== {tag}: grupos significativos (média das sementes) ===')
    print(n_sig.groupby(['conjunto', 'classe', 'cenario']).mean().unstack([0, 2]).round(1).to_string())
    print(f'\n=== {tag}: D1 × D2, média das sementes ===')
    r = comp[comp['par'] == 'D1 × D2'].groupby(['classe', 'conjunto', 'medida'])[['spearman', 'jaccard_sig_top10']].mean()
    print(r.unstack([1, 2]).round(2).to_string())


if __name__ == '__main__':
    main()
