# Pré-processamento de Imagens: diagnóstico e escolha de filtros

Trabalho prático de Processamento de Sinais e Imagens (2026), UESC.

A proposta é diagnosticar a degradação de cada imagem antes de filtrar, escolher e justificar o filtro e, depois, verificar se a escolha foi acertada.

## Andamento

- [x] Parte 1: diagnóstico das imagens 01 a 08 (e 09)
- [x] Parte 2: convolução própria, filtros × alternativas, PSNR/SSIM, binarização (04), gradientes (07) e desafio (09)
- [x] Parte 3: síntese e discussão (no relatório `Trabalho_Final_Brenda.pdf`)

## Estrutura

```
.
├── degradadas/              # imagens a processar (01 a 09)
├── referencia/              # versões sem degradação (exceto 04 e 09)
├── saida/
│   ├── parte1/              # figuras de diagnóstico e regioes_estatisticas.csv
│   └── parte2/              # figuras, metricas.csv e demais CSVs da Parte 2
├── parte1_diagnostico.py
├── convolucao_propria.py
├── parte2_filtros.py
├── imagem04.py
├── imagem07.py
├── imagem09.py
├── requirements.txt
└── Trabalho_Final_Brenda.pdf
```

## Como executar

Requer Python 3. Instalação das dependências:

```bash
pip install -r requirements.txt
```

Rode os comandos abaixo, na ordem, a partir da pasta do projeto. Todas as figuras e tabelas do relatório são geradas por eles.

```bash
python parte1_diagnostico.py degradadas saida --imagens   # Parte 1 (figuras + regioes_estatisticas.csv)
python convolucao_propria.py                              # Parte 2.1: convolução própria
python parte2_filtros.py degradadas referencia saida/parte2   # Parte 2.2/2.3: filtros e métricas (imagens 01 a 08)
python imagem04.py degradadas saida/parte2                # Parte 2.4: binarização da imagem 04
python imagem07.py degradadas referencia saida/parte2     # Parte 2.5: gradientes da imagem 07
python imagem09.py degradadas saida/parte2                # Parte 2.6: desafio da imagem 09
```

Sem a opção `--imagens`, `parte1_diagnostico.py` imprime só as estatísticas e grava o CSV, sem as figuras. Para uma única imagem (por exemplo, a 06): `python parte1_diagnostico.py degradadas saida --imagens 06`.

## Autora

Brenda Castro