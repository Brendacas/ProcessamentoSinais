"""
Parte 2, item 1 - Convolucao 2D propria (lacos) e comparacao com cv2.filter2D.

A convolucao e programada com lacos sobre os pixels e sobre a mascara, sem usar
nenhuma funcao pronta de filtragem. As bordas sao tratadas por replica ou por zeros
(indices fora da imagem sao "presos" na borda, ou valem 0).
Aplica-se a mascara de media 3x3 a imagem 01 e compara-se com cv2.filter2D.

Uso:
    python convolucao_propria.py [pasta_das_imagens] [pasta_de_saida]
Padrao: degradadas/  ->  saida/parte2/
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

PASTA_IMG = sys.argv[1] if len(sys.argv) > 1 else "degradadas"
PASTA_OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join("saida", "parte2")
IMAGEM = "01_camera_ruido.png"


def convolucao2d(img, mascara, borda="replica"):
    """Convolucao 2D: g(i,j) = soma_u soma_v h(u,v) * f(i-u+ph, j-v+pw).

    A mascara e espelhada (convolucao verdadeira). Para mascaras simetricas, como a
    de media, o resultado e igual ao da correlacao que cv2.filter2D calcula.
    borda: "replica" (repete o pixel da borda) ou "zeros" (fora da imagem vale 0).
    Devolve float64, sem arredondar.
    """
    f = img.astype(np.float64)
    H, W = f.shape
    kh, kw = mascara.shape
    ph, pw = kh // 2, kw // 2
    g = np.zeros((H, W), dtype=np.float64)
    for i in range(H):
        for j in range(W):
            soma = 0.0
            for u in range(kh):
                for v in range(kw):
                    ii = i - u + ph
                    jj = j - v + pw
                    if borda == "replica":
                        ii = min(max(ii, 0), H - 1)
                        jj = min(max(jj, 0), W - 1)
                    elif not (0 <= ii < H and 0 <= jj < W):
                        continue  # zeros: contribuicao nula
                    soma += mascara[u, v] * f[ii, jj]
            g[i, j] = soma
    return g


def para_uint8_arredondado(g):
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def para_uint8_truncado(g):
    return np.clip(g, 0, 255).astype(np.uint8)


def dif_max(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return d.max(), int((d > 0).sum()), d


def main():
    os.makedirs(PASTA_OUT, exist_ok=True)
    img = np.array(Image.open(os.path.join(PASTA_IMG, IMAGEM)).convert("L"))
    H, W = img.shape
    h = np.ones((3, 3)) / 9.0  # media 3x3

    g_rep = convolucao2d(img, h, "replica")
    g_zer = convolucao2d(img, h, "zeros")

    k32 = h.astype(np.float32)
    lib = {
        "rep": cv2.filter2D(img, -1, k32, borderType=cv2.BORDER_REPLICATE),
        "zer": cv2.filter2D(img, -1, k32, borderType=cv2.BORDER_CONSTANT),
        "def": cv2.filter2D(img, -1, k32),  # BORDER_REFLECT_101 (padrao do OpenCV)
        "rep_f": cv2.filter2D(img.astype(np.float64), cv2.CV_64F, h,
                              borderType=cv2.BORDER_REPLICATE),
    }

    cenarios = [
        ("A", "replica, arredondado, uint8", "cv2 BORDER_REPLICATE, uint8",
         para_uint8_arredondado(g_rep), lib["rep"]),
        ("B", "replica, TRUNCADO, uint8", "cv2 BORDER_REPLICATE, uint8",
         para_uint8_truncado(g_rep), lib["rep"]),
        ("C", "replica, arredondado, uint8", "cv2 padrao (BORDER_REFLECT_101), uint8",
         para_uint8_arredondado(g_rep), lib["def"]),
        ("D", "zeros, arredondado, uint8", "cv2 BORDER_CONSTANT, uint8",
         para_uint8_arredondado(g_zer), lib["zer"]),
        ("E", "replica, float64 (sem arredondar)", "cv2 BORDER_REPLICATE, float64",
         g_rep, lib["rep_f"]),
    ]

    linhas = []
    print(f"Imagem {IMAGEM}  {W}x{H}  mascara de media 3x3")
    print(f"{'cen':<4}{'propria':<36}{'biblioteca':<42}{'dif max':>12}{'px diferentes':>15}")
    difs = {}
    for cod, a, b, ga, gb in cenarios:
        m, n, d = dif_max(ga, gb)
        difs[cod] = d
        print(f"{cod:<4}{a:<36}{b:<42}{m:12.3g}{n:15d}")
        linhas.append([cod, a, b, f"{m:.6g}", n])

    # onde estao as diferencas do cenario C: so na borda?
    d = difs["C"]
    interior = d[1:-1, 1:-1]
    print(f"\nCenario C: dif max no interior = {interior.max():.3g}; "
          f"dif max na moldura de 1 px = {max(d[0,:].max(), d[-1,:].max(), d[:,0].max(), d[:,-1].max()):.3g}")

    with open(os.path.join(PASTA_OUT, "convolucao_comparacao.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cenario", "propria", "biblioteca", "diferenca_maxima_absoluta",
                    "pixels_diferentes"])
        w.writerows(linhas)

    # figura
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    fig.subplots_adjust(wspace=0.35)
    ax[0].imshow(img, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Imagem 01 original")
    ax[1].imshow(para_uint8_arredondado(g_rep), cmap="gray", vmin=0, vmax=255)
    ax[1].set_title("Convolucao propria (media 3x3, replica)", fontsize=9, pad=12)
    ax[2].imshow(lib["def"], cmap="gray", vmin=0, vmax=255)
    ax[2].set_title("cv2.filter2D (padrao: BORDER_REFLECT_101)", fontsize=9, pad=12)
    from scipy.ndimage import grey_dilation
    im = ax[3].imshow(grey_dilation(difs["C"], size=7), cmap="magma")
    ax[3].set_title("|propria - cv2 padrao| (borda engrossada)", fontsize=9, pad=12)
    fig.colorbar(im, ax=ax[3], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.savefig(os.path.join(PASTA_OUT, "convolucao_propria.png"), dpi=110,
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
