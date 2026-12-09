"""
Parte 2, item 4 - Imagem 04 (sem referencia): o criterio e a tarefa.

Binariza com o limiar de Otsu (a) a imagem SEM pre-processamento e (b) o resultado
dos filtros da Parte 1 (homomorfico, escolhido) e da alternativa (divisao pelo fundo),
cada um com 3 valores do parametro, e compara.

Sem referencia nao ha PSNR/SSIM. Como o texto e escuro sobre papel claro, um bom resultado
deve ter fracao parecida de pixels pretos (tinta) na esquerda, no centro e na direita
da pagina. Com iluminacao desigual, o limiar unico torna a esquerda quase toda preta e a
direita quase toda branca. A tabela mostra a fracao de preto em tres faixas verticais.

Uso:
    python imagem04.py [pasta_degradadas] [pasta_saida]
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
from PIL import Image

_args = sys.argv[1:]
PASTA_DEG = _args[0] if len(_args) > 0 else "degradadas"
PASTA_OUT = _args[1] if len(_args) > 1 else os.path.join("saida", "parte2")
# parte2_filtros le sys.argv ao ser importado; deixamos so as pastas dele em paz
sys.argv = [sys.argv[0], PASTA_DEG, "referencia", PASTA_OUT]
from parte2_filtros import f_divisao_fundo, f_homomorfico  # noqa: E402

NOME = "04_texto_iluminacao"
VARIANTES = (
    [("homomorfico (escolhido)", "D0", d, lambda im, p: f_homomorfico(im, p)) for d in (3, 6, 12)]
    + [("divisao_fundo (alternativa)", "sigma", s, lambda im, p: f_divisao_fundo(im, p))
       for s in (10, 20, 40)]
)


def otsu(img):
    """Devolve (limiar, binaria) com texto = 0 (preto) e papel = 255 (branco)."""
    t, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t), b


def fracao_preta_faixas(b):
    """% de pixels pretos em 3 faixas verticais: esquerda, centro, direita."""
    w = b.shape[1]
    cortes = [0, w // 3, 2 * w // 3, w]
    return [100.0 * np.mean(b[:, cortes[i]:cortes[i + 1]] == 0) for i in range(3)]


def main():
    os.makedirs(PASTA_OUT, exist_ok=True)
    arq = os.path.join(PASTA_DEG, NOME + ".png")
    img = np.array(Image.open(arq).convert("L"))

    itens = [("sem pre-processamento", "", None, img)]
    for filtro, pn, p, f in VARIANTES:
        itens.append((filtro, pn, p, f(img, p)))

    linhas, regs = [], []
    print(f"{NOME}  {img.shape[1]}x{img.shape[0]}   binarizacao de Otsu (texto = preto)")
    print(f"{'entrada':<30}{'param':>10}{'limiar':>8}{'%preto E':>10}{'%preto C':>10}"
          f"{'%preto D':>10}{'dif E-D':>9}")
    for filtro, pn, p, im in itens:
        t, b = otsu(im)
        e, c, d = fracao_preta_faixas(b)
        rot = "" if p is None else f"{pn}={p}"
        print(f"{filtro:<30}{rot:>10}{t:8.0f}{e:10.1f}{c:10.1f}{d:10.1f}{abs(e - d):9.1f}")
        linhas.append([filtro, rot, round(t, 1), round(e, 2), round(c, 2), round(d, 2),
                       round(abs(e - d), 2)])
        regs.append((filtro, rot, im, b, abs(e - d)))

    with open(os.path.join(PASTA_OUT, "imagem04_binarizacao.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entrada", "parametro", "limiar_otsu", "pct_preto_esquerda",
                    "pct_preto_centro", "pct_preto_direita", "dif_esquerda_direita"])
        w.writerows(linhas)

    # melhor = menor diferenca esquerda-direita entre os pre-processados
    melhor = min(regs[1:], key=lambda r: r[4])
    print(f"\nmais uniforme entre esquerda e direita: {melhor[0]} {melhor[1]} "
          f"(dif {melhor[4]:.1f} pontos percentuais; sem pre-proc.: {regs[0][4]:.1f})")

    # figura principal: original x melhor
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.2))
    ax[0, 0].imshow(regs[0][2], cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("original (sem pre-processamento)", fontsize=9)
    ax[0, 1].imshow(regs[0][3], cmap="gray", vmin=0, vmax=255)
    ax[0, 1].set_title(f"Otsu sobre a original (limiar {otsu(regs[0][2])[0]:.0f})", fontsize=9)
    ax[1, 0].imshow(melhor[2], cmap="gray", vmin=0, vmax=255)
    ax[1, 0].set_title(f"pre-processada: {melhor[0]} {melhor[1]}", fontsize=9)
    ax[1, 1].imshow(melhor[3], cmap="gray", vmin=0, vmax=255)
    ax[1, 1].set_title(f"Otsu sobre a pre-processada (limiar {otsu(melhor[2])[0]:.0f})",
                       fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(NOME, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_OUT, f"{NOME}_binarizacao.png"), dpi=130,
                bbox_inches="tight")
    plt.close(fig)

    # figura com todas as variantes
    fig, ax = plt.subplots(len(regs), 2, figsize=(9, 2.3 * len(regs)))
    for i, (filtro, rot, im, b, _) in enumerate(regs):
        ax[i, 0].imshow(im, cmap="gray", vmin=0, vmax=255)
        ax[i, 0].set_title(f"{filtro} {rot}".strip(), fontsize=8)
        ax[i, 1].imshow(b, cmap="gray", vmin=0, vmax=255)
        ax[i, 1].set_title("Otsu", fontsize=8)
        ax[i, 0].axis("off")
        ax[i, 1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_OUT, f"{NOME}_binarizacao_todas.png"), dpi=110,
                bbox_inches="tight")
    plt.close(fig)
    print(f"figuras e CSV em {PASTA_OUT}")


if __name__ == "__main__":
    main()
