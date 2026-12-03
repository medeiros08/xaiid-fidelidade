"""Teste de sensibilidade: a MI e o payload sem os fluxos ICMP (protocol == 1).

Não altera analisar.py nem os resultados já citados. Faz três coisas:
  1. grava cópias das amostras v2 sem os fluxos ICMP numa pasta temporária;
  2. roda analisar.py --modo v2 --payload nessas cópias, para XRCE e Zenoh, e copia as saídas para
     resultados/ com o sufixo _sem_icmp (ex.: v2_xrce_payload_sem_icmp_resumo.csv);
  3. grava resultados/v2_icmp_contagem.csv (fluxos ICMP por classe e cenário, nos blocos de treino, união das
     sementes) e resultados/v2_payload_media_sem_icmp.csv (média e mediana do payload src2dst por classe e cenário,
     com e sem ICMP, na mesma amostra).

Uso: python -I analisar_sem_icmp.py PASTA_AMOSTRAS PASTA_TEMP resultados/
"""
import shutil
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import pandas as pd

from analisar import TARGET, TREINO, adicionar_payload

CENARIOS = ('D1', 'D2', 'D3')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    amostras, temp, saida = (Path(p) for p in sys.argv[1:4])
    (temp / 'amostras').mkdir(parents=True, exist_ok=True)
    contagem, medias = [], []
    for prot in ('xrce', 'zenoh'):
        copias = []
        for cen in CENARIOS:
            df = pd.read_csv(amostras / f'v2_{prot}_{cen}.csv', low_memory=False)
            icmp = df['protocol'].eq(1)
            usado = df.filter(regex=r'^s_\d+$').any(axis=1) & df['bloco'].isin(TREINO)
            for classe, g in df[usado].groupby(TARGET):
                contagem.append({'protocolo': prot, 'cenario': cen, 'classe': classe, 'n': len(g),
                                 'n_icmp': int(g['protocol'].eq(1).sum())})
            pl, _ = adicionar_payload(df[usado])
            for rotulo, g in (('com_icmp', pl), ('sem_icmp', pl[~pl['protocol'].eq(1)])):
                for classe, h in g.groupby(TARGET):
                    medias.append({'protocolo': prot, 'cenario': cen, 'classe': classe, 'versao': rotulo,
                                   'n': len(h), 'pl_src2dst_mean_ps_media': h['pl_src2dst_mean_ps'].mean(),
                                   'pl_src2dst_mean_ps_mediana': h['pl_src2dst_mean_ps'].median(),
                                   'src2dst_mean_ps_media': h['src2dst_mean_ps'].mean()})
            destino = temp / 'amostras' / f'v2_{prot}_{cen}.csv'
            df[~icmp].to_csv(destino, index=False)
            copias.append(str(destino))
        out = temp / f'saida_{prot}'
        cmd = [sys.executable, '-I', str(AQUI / 'analisar.py'), str(out), '--modo', 'v2', '--protocolo', prot,
               '--payload', *copias]
        print('>>', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        tag = f'v2_{prot}_payload'
        for f in out.glob(f'{tag}_*.csv'):
            shutil.copy(f, saida / f.name.replace(tag, f'{tag}_sem_icmp'))
    pd.DataFrame(contagem).to_csv(saida / 'v2_icmp_contagem.csv', index=False)
    pd.DataFrame(medias).round(2).to_csv(saida / 'v2_payload_media_sem_icmp.csv', index=False)
    print('ok')


if __name__ == '__main__':
    main()
