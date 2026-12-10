"""
Parte 2, item 5 - Imagem 07: filtros de gradiente (Roberts, Prewitt, Sobel, Laplaciano)
aplicados (a) direto na imagem degradada e (b) na imagem pre-filtrada.

Pre-filtros testados: o escolhido na Parte 1 (gaussiano) e o melhor da alternativa (mediana).
Edite PRE_FILTROS abaixo para usar os parametros que deram o melhor resultado nas suas
metricas (item 3).

Como a 07 tem referencia, ha uma medida numerica: razao borda/fundo = magnitude media do
gradiente sobre as bordas do tabuleiro / magnitude media fora delas. As bordas sao tiradas
do gradiente de Sobel da imagem de referencia. Quanto maior a razao, mais o mapa mostra
bordas e menos mostra ruido.

Uso:
    python imagem07.py [pasta_degradadas] [pasta_referencia] [pasta_saida]
Padrao: degradadas/  referencia/  saida/parte2/
Precisa de parte2_filtros.py na mesma pasta (reaproveita os filtros).
"""
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_args = sys.argv[1:]
PASTA_DEG = _args[0] if len(_args) > 0 else "degradadas"
PASTA_REF = _args[1] if len(_args) > 1 else "referencia"
PASTA_OUT = _args[2] if len(_args) > 2 else os.path.join("saida", "parte2")
sys.argv = [sys.argv[0], PASTA_DEG, PASTA_REF, PASTA_OUT]
from parte2_filtros import achar_referencia, carregar, f_gaussiano, f_mediana  # noqa: E402

NOME = "07_xadrez_bordas_ruido"

# (rotulo, funcao).  Ajuste os parametros ao melhor resultado das suas metricas.
PRE_FILTROS = [
    ("gaussiano sigma=2 (Tabela 1)", lambda im: f_gaussiano(im, 2)),
    ("mediana 5x5 (melhor PSNR)", lambda im: f_mediana(im, 5)),
]

# ----------------------------------------------------------------------------
# operadores de gradiente (correlacao com mascaras; Roberts usa 2x2 com ancora no canto)
# ----------------------------------------------------------------------------
ROBERTS = (np.array([[1, 0], [0, -1]], np.float32), np.array([[0, 1], [-1, 0]], np.float32))
PREWITT = (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32),
           np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32))
SOBEL = (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
         np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32))
LAPLACIANO = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def corr(img, k):
    ancora = (0, 0) if k.shape == (2, 2) else (-1, -1)
    return cv2.filter2D(img.astype(np.float32), cv2.CV_32F, k, anchor=ancora,
                        borderType=cv2.BORDER_REPLICATE)


def magnitude(img, par):
    gx, gy = corr(img, par[0]), corr(img, par[1])
    return np.sqrt(gx ** 2 + gy ** 2)


OPERADORES = [
    ("Roberts", lambda im: magnitude(im, ROBERTS)),
    ("Prewitt", lambda im: magnitude(im, PREWITT)),
    ("Sobel", lambda im: magnitude(im, SOBEL)),
    ("Laplaciano", lambda im: np.abs(corr(im, LAPLACIANO))),
]


def mascara_bordas(ref):
    """bordas do tabuleiro: Sobel da referencia > 20% do maximo, engrossado por 2 px"""
    m = magnitude(ref, SOBEL)
    b = (m > 0.2 * m.max()).astype(np.uint8)
    return cv2.dilate(b, np.ones((5, 5), np.uint8)).astype(bool)


def razao(mapa, borda):
    return float(mapa[borda].mean() / max(mapa[~borda].mean(), 1e-9))


def main():
    os.makedirs(PASTA_OUT, exist_ok=True)
    img = carregar(os.path.join(PASTA_DEG, NOME + ".png"))
    arq_ref = achar_referencia(NOME)
    ref = carregar(arq_ref) if arq_ref else None
    borda = mascara_bordas(ref) if ref is not None and ref.shape == img.shape else None

    entradas = [("degradada (sem pre-filtro)", img)] + [(r, f(img)) for r, f in PRE_FILTROS]
    mapas = {(o, e): fo(im) for o, fo in OPERADORES for e, im in entradas}

    linhas = []
    print(f"{NOME}  razao borda/fundo do mapa de gradiente (maior = mais borda, menos ruido)")
    cab = f"{'operador':<12}" + "".join(f"{e[:26]:>30}" for e, _ in entradas)
    print(cab)
    for o, _ in OPERADORES:
        vals = [razao(mapas[(o, e)], borda) if borda is not None else float("nan")
                for e, _ in entradas]
        print(f"{o:<12}" + "".join(f"{v:30.2f}" for v in vals))
        linhas.append([o] + [round(v, 3) for v in vals])
    with open(os.path.join(PASTA_OUT, "imagem07_gradientes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["operador"] + [e for e, _ in entradas])
        w.writerows(linhas)

    # figura: linhas = operadores, colunas = entradas; mesma escala por operador
    fig, ax = plt.subplots(len(OPERADORES), len(entradas), figsize=(3.3 * len(entradas),
                           3.2 * len(OPERADORES)), constrained_layout=True)
    for i, (o, _) in enumerate(OPERADORES):
        vmax = max(np.percentile(mapas[(o, e)], 99.5) for e, _ in entradas)
        for j, (e, _) in enumerate(entradas):
            ax[i, j].imshow(mapas[(o, e)], cmap="gray", vmin=0, vmax=vmax)
            t = f"{o}\n{e}"
            if borda is not None:
                t += f"  (razao {razao(mapas[(o, e)], borda):.2f})"
            ax[i, j].set_title(t, fontsize=8)
            ax[i, j].axis("off")
    fig.suptitle(NOME + ": mapas de borda (mesma escala por operador)", fontsize=10)
    fig.savefig(os.path.join(PASTA_OUT, f"{NOME}_gradientes.png"), dpi=110,
                bbox_inches="tight")
    plt.close(fig)
    print(f"figura e CSV em {PASTA_OUT}")


if __name__ == "__main__":
    main()
