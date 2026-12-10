"""
Parte 2, item 6 - Desafio (imagem 09): sal e pimenta + ruido gaussiano.

Compara a SEQUENCIA proposta com a ORDEM INVERSA, sem referencia, usando as ferramentas da
Parte 1: histograma (pixels em 0 e 255), media e desvio das regioes homogeneas, e uma medida
de impulsos residuais (pixels que destoam > 40 niveis da mediana 5x5 da propria imagem).

Sequencia proposta (edite SEQUENCIA para testar outros parametros):
    1) mediana 3x3  (remove o sal e pimenta)   2) gaussiano sigma=1  (reduz o ruido gaussiano)
A ordem inversa aplica os mesmos filtros na ordem contraria.

Uso:
    python imagem09.py [pasta_degradadas] [pasta_saida]
Padrao: degradadas/  ->  saida/parte2/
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
PASTA_OUT = _args[1] if len(_args) > 1 else os.path.join("saida", "parte2")
sys.argv = [sys.argv[0], PASTA_DEG, "referencia", PASTA_OUT]
from parte2_filtros import carregar, f_gaussiano, f_mediana  # noqa: E402

NOME = "09_desafio_ruido_misto"
SEQUENCIA = [("mediana 3x3", lambda im: f_mediana(im, 3)),
             ("gaussiano sigma=1", lambda im: f_gaussiano(im, 1.0))]
# mesmas regioes da Parte 1: (nome, r0, r1, c0, c1)
REGIOES = [("predio_claro", 34, 66, 132, 164), ("gramado", 110, 135, 150, 180),
           ("casaco", 155, 190, 5, 30)]
ZOOM = (10, 74, 60, 124)  # recorte 64x64 (ampliado 4x na figura)


def aplicar(img, filtros):
    for _, f in filtros:
        img = f(img)
    return img


def impulsos_residuais(img, limiar=40):
    """% de pixels que destoam mais de `limiar` niveis da mediana 5x5 da propria imagem"""
    d = np.abs(img.astype(np.int16) - cv2.medianBlur(img, 5).astype(np.int16))
    return 100.0 * float(np.mean(d > limiar))


def estat(img):
    linha = {"pct_0": 100.0 * np.mean(img == 0), "pct_255": 100.0 * np.mean(img == 255),
             "impulsos_residuais": impulsos_residuais(img)}
    for nome, r0, r1, c0, c1 in REGIOES:
        r = img[r0:r1, c0:c1].astype(float)
        linha[nome + "_media"] = r.mean()
        linha[nome + "_desvio"] = r.std(ddof=1)
    return linha


def main():
    os.makedirs(PASTA_OUT, exist_ok=True)
    img = carregar(os.path.join(PASTA_DEG, NOME + ".png"))
    nomes = [n for n, _ in SEQUENCIA]
    pipes = [("degradada (sem filtro)", img),
             ("sequencia: " + " -> ".join(nomes), aplicar(img, SEQUENCIA)),
             ("inversa: " + " -> ".join(nomes[::-1]), aplicar(img, SEQUENCIA[::-1]))]

    res = [(rot, im, estat(im)) for rot, im in pipes]
    cols = ["pct_0", "pct_255", "impulsos_residuais"] + [f"{n}_desvio" for n, *_ in REGIOES]
    print(f"{NOME}: pixels em 0/255, impulsos residuais e desvio padrao das regioes")
    print(f"{'caso':<44}" + "".join(f"{c[:14]:>16}" for c in cols))
    for rot, _, e in res:
        print(f"{rot:<44}" + "".join(f"{e[c]:16.2f}" for c in cols))
    with open(os.path.join(PASTA_OUT, "imagem09_ordem.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["caso"] + list(res[0][2].keys()))
        for rot, _, e in res:
            w.writerow([rot] + [round(v, 3) for v in e.values()])

    zr0, zr1, zc0, zc1 = ZOOM
    fig, ax = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    for j, (rot, im, e) in enumerate(res):
        ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(rot, fontsize=9)
        ax[1, j].imshow(im[zr0:zr1, zc0:zc1], cmap="gray", vmin=0, vmax=255,
                        interpolation="nearest")
        ax[1, j].set_title(f"zoom 4x  |  impulsos residuais {e['impulsos_residuais']:.2f}%",
                           fontsize=9)
        ax[2, j].bar(np.arange(256), np.bincount(im.ravel(), minlength=256), width=1.0,
                     color="0.3")
        ax[2, j].set_yscale("log")
        ax[2, j].set_title(f"histograma  |  0: {e['pct_0']:.2f}%  255: {e['pct_255']:.2f}%",
                           fontsize=9)
        ax[2, j].set_xlabel("tom de cinza")
        ax[0, j].axis("off")
        ax[1, j].axis("off")
    fig.suptitle(NOME + ": sequencia x ordem inversa", fontsize=11)
    fig.savefig(os.path.join(PASTA_OUT, f"{NOME}_ordem.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"figura e CSV em {PASTA_OUT}")


if __name__ == "__main__":
    main()
