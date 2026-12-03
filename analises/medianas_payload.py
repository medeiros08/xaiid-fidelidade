"""Medianas por classe e cenário das features de tamanho, com e sem o cabeçalho descontado.

Usa as amostras v2 de amostrar.py (fluxos marcados em pelo menos uma semente) e adicionar_payload de analisar.py.
Grava resultados/v2_payload_medianas.csv: protocolo, cenario, classe, n, e a mediana de cada feature de tamanho
(min/mean/max por sentido) na versão bruta e na pl_.

Uso: python -I medianas_payload.py PASTA_AMOSTRAS resultados/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from analisar import TARGET, adicionar_payload

STATS = [f'{d}_{s}_ps' for d in ('bidirectional', 'src2dst', 'dst2src') for s in ('min', 'mean', 'max')]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    amostras, saida = Path(sys.argv[1]), Path(sys.argv[2])
    linhas = []
    for prot in ('xrce', 'zenoh'):
        for cen in ('D1', 'D2', 'D3'):
            df = pd.read_csv(amostras / f'v2_{prot}_{cen}.csv', low_memory=False)
            df = df[df.filter(regex=r'^s_\d+$').any(axis=1)]
            df, _ = adicionar_payload(df)
            for classe, g in df.groupby(TARGET):
                row = {'protocolo': prot, 'cenario': cen, 'classe': classe, 'n': len(g)}
                for c in STATS:
                    row[c] = g[c].median()
                    row['pl_' + c] = g['pl_' + c].median()
                linhas.append(row)
    res = pd.DataFrame(linhas)
    res.to_csv(saida / 'v2_payload_medianas.csv', index=False)
    pd.set_option('display.width', 250)
    cols = ['src2dst_min_ps', 'pl_src2dst_min_ps', 'src2dst_mean_ps', 'pl_src2dst_mean_ps',
            'bidirectional_min_ps', 'pl_bidirectional_min_ps', 'bidirectional_max_ps', 'pl_bidirectional_max_ps']
    print(res.set_index(['protocolo', 'classe', 'cenario'])[cols].sort_index().to_string())


if __name__ == '__main__':
    main()
