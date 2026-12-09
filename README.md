# Pré-processamento de Imagens: diagnóstico e escolha de filtros
 
Trabalho prático da disciplina Processamento de Sinais e Imagens (2026).
 
A proposta é diagnosticar a degradação de cada imagem antes de filtrar, escolher e justificar o filtro e, depois, verificar se a escolha foi acertada.
 
## Andamento
 
- [x] Parte 1: diagnóstico das imagens
- [x] Parte 2, item 1: convolução 2D própria
- [ ] Parte 2: comparação de filtros e métricas (PSNR e SSIM)
- [ ] Parte 3: síntese e discussão
 
## Estrutura
 
```
.
├── degradadas/              # imagens a processar (01 a 09)
├── referencia/              # versões sem degradação (exceto 04 e 09)
├── saida/
│   ├── parte1/              # figuras de diagnóstico e estatísticas
│   └── parte2/              # resultados da convolução
├── parte1_diagnostico.py
└── convolucao_propria.py
```
 
## Como executar
 
Requer Python 3.
 
```bash
pip install numpy matplotlib pillow opencv-python
```
 
### Parte 1: diagnóstico
 
```bash
python parte1_diagnostico.py                          # todas as imagens
python parte1_diagnostico.py degradadas saida 06      # somente a imagem 06
```
 
Para cada imagem é gerada uma figura em `saida/parte1/` com:
 
1. imagem inteira e região ampliada
2. histograma
3. espectro de magnitude `log(1 + |F|)`
4. média e desvio padrão de regiões homogêneas
5. perfil de intensidade de uma linha
 
O arquivo `regioes_estatisticas.csv` é sobrescrito a cada execução e contém apenas as imagens processadas nela.
 
### Parte 2: convolução própria
 
```bash
python convolucao_propria.py
```
 
Aplica uma máscara de média 3×3 à imagem 01, usando laços, e compara o resultado com `cv2.filter2D`.
 
| Cenário | Comparação | Diferença máxima | Pixels diferentes |
|---|---|---|---|
| A | Borda por réplica, arredondado | 0 | 0 |
| B | Réplica, truncado em vez de arredondado | 1 | 31921 |
| C | Réplica contra a borda padrão do OpenCV (`BORDER_REFLECT_101`) | 23 | 957 |
| D | Borda com zeros, arredondado | 0 | 0 |
| E | Réplica em `float64` | 8,5 × 10⁻¹⁴ | 31791 |
 
Com o mesmo tratamento de borda e arredondamento, as saídas são idênticas. As diferenças vêm da conversão para inteiro (B), do tratamento de borda (C) e da precisão de ponto flutuante (E).
 
## Autora
 
Brenda Castro
 
