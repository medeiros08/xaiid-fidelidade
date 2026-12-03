# XAIID · Fidelidade entre testbed físico e emulação em IDS

Código das análises que comparam um testbed físico (D1) com emulações em Docker (D2, e D3 com 100 nós) de redes que usam os protocolos **XRCE-DDS** e **Zenoh**, no contexto de detecção de intrusão com aprendizado de máquina. Faz parte do projeto de pesquisa XAIID (estratégias inteligentes e explicáveis para detecção de intrusões em sistemas ciber-físicos).

A pergunta central é: as features que um IDS considera importantes no ambiente físico continuam importantes no emulado? E um modelo treinado num ambiente funciona no outro?

## O que tem aqui

```
analises/
  amostrar.py      sorteia amostras dos CSVs de fluxos (lidos de dentro dos ZIPs), com várias sementes
  analisar.py      informação mútua por classe, top 10, Jaccard e Spearman entre cenários
  analisar_sem_icmp.py  teste de sensibilidade: a mesma análise, com payload, sem os fluxos ICMP
  classificar.py   Random Forest com treino num cenário e teste nos outros (D1 ↔ D2, e D3 se for passado)
  permutacao.py    importância por permutação por classe, por grupos de features correlacionadas
  medianas_payload.py  medianas das features de tamanho por classe, com e sem o cabeçalho descontado
  figura.py        figura-resumo físico × emulado (informação mútua e permutação)
  janela.py        features de janela (fluxos por intervalo de tempo)
notebook/
  celulas_v2.py               células extras para o notebook do grupo (piso de ruído, permutação por grupos)
  celulas_v3_sem_tamanho.py   comparação sem as features de tamanho de pacote
  celula_validacao_dos.py     teste se DoS-Heavy e DoS-Light são separáveis
```

As células da pasta `notebook/` foram escritas para um notebook interno do grupo e dependem de variáveis definidas nele (`data`, `part`, `read_x`, `features` etc.). Os scripts da pasta `analises/` funcionam sozinhos.

## Dados

Os datasets **não estão neste repositório**. São fluxos bidirecionais extraídos com o nfstream 6.6.0 (57 features estatísticas de duração, contagem, tamanho, intervalo entre pacotes e flags TCP) e pertencem aos autores do dataset. Os scripts esperam os ZIPs originais, com a estrutura `<variante>/<cenário>/dataset-xrce.csv` e `dataset-zenoh.csv`, e conferem a integridade pelo SHA-256 publicado com eles.

## Como rodar

Python 3.11 ou mais recente:

```
python -m venv .venv
.venv\Scripts\activate        # no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

1. Sortear as amostras (exemplo: XRCE-DDS, cenário D1, regra de blocos de 3 h):

   ```
   python -I analises/amostrar.py sem-ruido_D1_v2.zip sem-ruido/D1/dataset-xrce.csv D1 amostras/v2_xrce_D1.csv --modo blocos --ancora <início da captura em ms>
   ```

   Repita para D2 e D3. O modo `classe` sorteia por classe, sem blocos, para cenários com cronogramas diferentes.

2. Comparar os rankings de features entre os cenários (5 sementes):

   ```
   python -I analises/analisar.py resultados --modo v2 --protocolo xrce amostras/v2_xrce_D1.csv amostras/v2_xrce_D2.csv amostras/v2_xrce_D3.csv
   ```

   Com `--contra-benign`, cada ataque é comparado só com o tráfego benigno. Com `--payload`, entram também as features de payload e os conjuntos `payload` e `payload_sem_flags`.

   Teste de sensibilidade sem os fluxos ICMP (amostras v2 de XRCE e Zenoh, D1 a D3). Grava cópias das amostras sem ICMP na pasta temporária, roda o `analisar.py --payload` nelas e salva as saídas com o sufixo `_sem_icmp`:

   ```
   python -I analises/analisar_sem_icmp.py amostras temp resultados
   ```

3. Treino e teste cruzados:

   ```
   python -I analises/classificar.py resultados --protocolo xrce amostras/v2_xrce_D1.csv amostras/v2_xrce_D2.csv
   ```

   Aceita `--payload` como o passo 2, e `--janela` para incluir as features de `janela.py`. Com uma terceira amostra (D3), treina e testa em todos os pares, e os arquivos de saída ganham o sufixo dos cenários.

4. Importância por permutação (conjuntos `payload` e `payload` + janela; na v2, as features de janela sempre entram):

   ```
   python -I analises/permutacao.py resultados --protocolo xrce amostras/v2_xrce_D1.csv amostras/v2_xrce_D2.csv amostras/v2_xrce_D3.csv
   python -I analises/permutacao.py resultados --modo nsb --protocolo zenoh --janela amostras/nsb_zenoh_D1.csv amostras/nsb_zenoh_D2.csv
   ```

   Com `--so-comparar`, relê as tabelas já gravadas e refaz só a comparação entre cenários.

5. Medianas das features de tamanho, com e sem o cabeçalho descontado (opcional):

   ```
   python -I analises/medianas_payload.py amostras resultados
   ```

6. Figura-resumo. Lê os arquivos `*_payload_resumo.csv` do passo 2 (com `--payload`) e `*_permutacao_comparacao.csv` do passo 4, de `v2_xrce`, `v2_zenoh`, `nsb_xrce` e `nsb_zenoh`:

   ```
   python -I analises/figura.py resultados/
   ```

## Método, em resumo

- **Amostra.** Até 150 fluxos por bloco de 3 h e classe, excluindo 4 min junto às fronteiras dos blocos. Os blocos 1, 3, 5, 6, 7, 8 e 10 são de treino, e os blocos 4, 9 e 11, de teste.
- **Importância.** Informação mútua de cada feature com o alvo binário "é desta classe ou não", calculada no treino. Como segunda medida, importância por permutação na validação (blocos 2 e 12): um Random Forest um-contra-resto por classe, permutando grupos de features com |Spearman| ≥ 0,9, medida pela queda de average precision e pelo aumento de log-loss.
- **Comparação.** O índice de Jaccard entre os dez primeiros atributos de cada cenário (1 = mesmas features, 0 = nenhuma em comum) é comparado com o valor esperado por acaso. O Spearman compara a ordem completa. Todas as análises são repetidas com cinco sementes (20261117 a 20261121).
- **Conjuntos de features.** As análises rodam com todas as features, sem as de tamanho (`*_bytes`, `*_ps`), que carregam diferenças do ambiente de captura (por exemplo, o padding do quadro Ethernet), e sem tamanho nem flags TCP. Com `--payload`, as 15 features de tamanho são trocadas por versões de payload (`pl_*`), que descontam o cabeçalho até a camada 4 em cada sentido (42 B em UDP/ICMP, 54 ou 66 B em TCP) e aplicam um piso que neutraliza o padding a 60 B.

## Autor

Arthur de Freitas Medeiros, bolsista de iniciação científica no projeto XAIID (UNIPAMPA).

## Licença

O código está sob a licença MIT (veja `LICENSE`). Os datasets não fazem parte do repositório nem da licença.
