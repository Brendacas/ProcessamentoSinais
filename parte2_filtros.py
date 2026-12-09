"""
Parte 2, itens 2 e 3 - Filtro escolhido x alternativa, com metricas.

Para cada imagem 01 a 08:
  * aplica o filtro escolhido na Parte 1 e pelo menos um alternativo, cada um com 3 valores
    do parametro principal (EXPERIMENTOS, abaixo; edite se mudar a escolha da Tabela 1);
  * se existir a imagem de referencia, calcula PSNR e SSIM de cada resultado, desenha
    metrica x parametro e a imagem-diferenca (referencia - resultado) do melhor resultado.

Saidas em saida/parte2/ :
    <imagem>_filtros.png    grade com a degradada, os resultados e (se houver) a referencia
    <imagem>_metricas.png   PSNR e SSIM contra o parametro (so com referencia)
    <imagem>_diferenca.png  referencia, melhor resultado e referencia - resultado
    metricas.csv            todas as execucoes

Uso:
    python parte2_filtros.py [pasta_degradadas] [pasta_referencia] [pasta_saida]
Padrao: degradadas/  referencia/  saida/parte2/
"""
import csv
import glob
import os
import sys
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

PASTA_DEG = sys.argv[1] if len(sys.argv) > 1 else "degradadas"
PASTA_REF = sys.argv[2] if len(sys.argv) > 2 else "referencia"
PASTA_OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join("saida", "parte2")


# ----------------------------------------------------------------------------
# utilitarios
# ----------------------------------------------------------------------------
def u8(x):
    """arredonda e satura em [0, 255]"""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def estica(x, p_lo=1.0, p_hi=99.0):
    """alongamento linear de contraste entre dois percentis"""
    lo, hi = np.percentile(x, [p_lo, p_hi])
    return u8((x - lo) / max(hi - lo, 1e-9) * 255.0)


def grade_freq(shape):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    return yy - h // 2, xx - w // 2


# ----------------------------------------------------------------------------
# filtros  (todos recebem uint8 e devolvem uint8)
# ----------------------------------------------------------------------------
def f_gaussiano(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), float(sigma))


def f_media(img, k):
    return cv2.blur(img, (int(k), int(k)))


def f_mediana(img, k):
    return cv2.medianBlur(img, int(k))


def detectar_picos(img, max_pares=4, limiar=0.15):
    """Picos do espectro fora do centro. Devolve [(dy, dx), ...] de um dos dois lados de
    cada par simetrico. Para ao achar um pico menor que `limiar` x o maior."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    M = np.abs(F)
    h, w = M.shape
    cy, cx = h // 2, w // 2
    dy, dx = grade_freq(M.shape)
    M = np.where(np.hypot(dy, dx) > 0.08 * min(h, w), M, 0.0)
    picos, ref = [], None
    for _ in range(max_pares):
        iy, ix = np.unravel_index(np.argmax(M), M.shape)
        v = M[iy, ix]
        ref = v if ref is None else ref
        if v < limiar * ref:
            break
        picos.append((int(iy - cy), int(ix - cx)))
        for py, px in ((iy, ix), (2 * cy - iy, 2 * cx - ix)):  # pico e seu simetrico
            M[max(py - 4, 0):py + 5, max(px - 4, 0):px + 5] = 0.0
    return picos


_PICOS_IMPRESSOS = set()


def f_notch(img, raio):
    """Rejeita-pico gaussiano nos picos do espectro (e nos simetricos)."""
    picos = detectar_picos(img)
    chave = (img.shape, tuple(picos))
    if chave not in _PICOS_IMPRESSOS:
        _PICOS_IMPRESSOS.add(chave)
        print(f"    notch: picos (dy,dx) = {picos}")
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    dy, dx = grade_freq(F.shape)
    H = np.ones(F.shape)
    for (py, px) in picos:
        for sy, sx in ((py, px), (-py, -px)):
            d2 = (dy - sy) ** 2 + (dx - sx) ** 2
            H *= 1.0 - np.exp(-d2 / (2.0 * raio ** 2))
    return u8(np.real(np.fft.ifft2(np.fft.ifftshift(F * H))))


def f_homomorfico(img, d0, gama_l=0.3, gama_h=1.5):
    """log -> passa-alta gaussiano no dominio da frequencia -> exp (ilumina lenta x detalhe).

    A FFT trata a imagem como periodica; uma rampa de iluminacao cria uma descontinuidade
    entre as bordas esquerda e direita e gera artefatos. Por isso a imagem e espelhada nos
    quatro lados antes da FFT e recortada depois. d0 e dado em ciclos por imagem original."""
    z = np.log1p(img.astype(np.float64))
    h, w = z.shape
    ext = np.block([[z, z[:, ::-1]], [z[::-1, :], z[::-1, ::-1]]])
    Z = np.fft.fftshift(np.fft.fft2(ext))
    dy, dx = grade_freq(Z.shape)
    D2 = dy ** 2 + dx ** 2
    H = (gama_h - gama_l) * (1.0 - np.exp(-D2 / (2.0 * (2.0 * d0) ** 2))) + gama_l
    s = np.real(np.fft.ifft2(np.fft.ifftshift(Z * H)))[:h, :w]
    return estica(np.expm1(s), 0.5, 99.5)


def f_divisao_fundo(img, sigma):
    """divide pela iluminacao estimada com um gaussiano grande"""
    fundo = cv2.GaussianBlur(img.astype(np.float32), (0, 0), float(sigma))
    return estica(img.astype(np.float32) / np.maximum(fundo, 1.0), 0.5, 99.5)


def f_alongamento(img, corte):
    """alongamento linear com corte de `corte`% em cada cauda (0 = minimo-maximo)"""
    return estica(img.astype(np.float64), float(corte), 100.0 - float(corte))


def f_equaliza(img, _=None):
    return cv2.equalizeHist(img)


def f_clahe(img, clip):
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(img)


def f_unsharp(img, sigma, ganho=1.5):
    """mascara de nitidez: f + ganho * (f - gaussiano(f))"""
    f = img.astype(np.float32)
    return u8(f + ganho * (f - cv2.GaussianBlur(f, (0, 0), float(sigma))))


SIGMA_PSF = 2.1  # borda 10-90% = 5,4 px  ->  sigma = 5,4 / 2,563 ~ 2,1 px (PSF gaussiana)


def f_wiener(img, K):
    """deconvolucao de Wiener com PSF gaussiana (sigma = SIGMA_PSF) e razao ruido/sinal K"""
    f = img.astype(np.float64)
    h, w = f.shape
    u = np.fft.fftfreq(w)[None, :]
    v = np.fft.fftfreq(h)[:, None]
    H = np.exp(-2.0 * np.pi ** 2 * SIGMA_PSF ** 2 * (u ** 2 + v ** 2))
    G = np.conj(H) / (np.abs(H) ** 2 + float(K))
    return u8(np.real(np.fft.ifft2(np.fft.fft2(f) * G)))


def f_log_gauss_exp(img, sigma):
    """speckle multiplicativo: log vira soma, suaviza, volta com exp"""
    l = np.log1p(img.astype(np.float32))
    l = cv2.GaussianBlur(l, (0, 0), float(sigma))
    return u8(np.expm1(l))


# ----------------------------------------------------------------------------
# EXPERIMENTOS: (nome do filtro, papel, nome do parametro, funcao, [3 valores])
# O "escolhido" e o da Tabela 1 (Parte 1). Se mudar de ideia, edite aqui e registre
# a mudanca na Parte 3.
# ----------------------------------------------------------------------------
EXPERIMENTOS = {
    "01_camera_ruido": [
        ("gaussiano", "escolhido", "sigma", f_gaussiano, [0.5, 1, 2]),
        ("mediana", "alternativa", "janela", f_mediana, [3, 5, 7]),
    ],
    "02_moedas_sal_pimenta": [
        ("mediana", "escolhido", "janela", f_mediana, [3, 5, 7]),
        ("media", "alternativa", "janela", f_media, [3, 5, 7]),
    ],
    "03_lua_ruido_periodico": [
        ("notch", "escolhido", "raio", f_notch, [2, 4, 8]),
        ("gaussiano", "alternativa", "sigma", f_gaussiano, [1, 2, 3]),
    ],
    "04_texto_iluminacao": [
        ("homomorfico", "escolhido", "D0", f_homomorfico, [3, 6, 12]),
        ("divisao_fundo", "alternativa", "sigma_fundo", f_divisao_fundo, [10, 20, 40]),
    ],
    "05_tijolos_baixo_contraste": [
        ("alongamento", "escolhido", "corte_%", f_alongamento, [0, 1, 2]),
        ("CLAHE", "alternativa", "clip", f_clahe, [1, 2, 4]),
        ("equalizacao", "alternativa", "-", f_equaliza, [0]),
    ],
    "06_fantoma_borrado": [
        ("unsharp", "escolhido", "sigma", f_unsharp, [1, 2, 3]),
        ("wiener", "alternativa", "K", f_wiener, [0.001, 0.01, 0.1]),
    ],
    "07_xadrez_bordas_ruido": [
        ("gaussiano", "escolhido", "sigma", f_gaussiano, [1, 2, 3]),
        ("mediana", "alternativa", "janela", f_mediana, [3, 5, 7]),
    ],
    "08_celula_speckle": [
        ("mediana", "escolhido", "janela", f_mediana, [3, 5, 7]),
        ("log-gauss-exp", "alternativa", "sigma", f_log_gauss_exp, [1, 2, 3]),
    ],
}


# ----------------------------------------------------------------------------
# metricas, figuras
# ----------------------------------------------------------------------------
def carregar(caminho):
    return np.array(Image.open(caminho).convert("L"))


def achar_referencia(nome):
    """referencia/<mesmo nome>.png ou, senao, o primeiro arquivo com o mesmo numero NN_"""
    exato = os.path.join(PASTA_REF, nome + ".png")
    if os.path.exists(exato):
        return exato
    cand = sorted(glob.glob(os.path.join(PASTA_REF, nome[:3] + "*")))
    return cand[0] if cand else None


def metricas(ref, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (float(psnr(ref, x, data_range=255)),
                float(ssim(ref, x, data_range=255)))


def rotulo(p):
    return f"{p:g}" if isinstance(p, (int, float)) else str(p)


def fig_filtros(nome, img, ref, resultados, exps, pasta):
    linhas = len(exps)
    ncol = 1 + 3 + (1 if ref is not None else 0)
    fig, axs = plt.subplots(linhas, ncol, figsize=(3.2 * ncol, 3.3 * linhas), squeeze=False)
    for i, (fn, papel, pn, _, params) in enumerate(exps):
        axs[i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axs[i, 0].set_title("degradada" + (f"\nPSNR {resultados['base'][0]:.2f}  "
                                           f"SSIM {resultados['base'][1]:.3f}"
                                           if ref is not None else ""), fontsize=8)
        sel = [r for r in resultados["lista"] if r["filtro"] == fn]
        for j in range(3):
            ax = axs[i, 1 + j]
            if j < len(sel):
                r = sel[j]
                ax.imshow(r["saida"], cmap="gray", vmin=0, vmax=255)
                t = f"{fn} ({papel})\n{pn}={rotulo(r['p'])}"
                if ref is not None:
                    t += f"\nPSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}"
                ax.set_title(t, fontsize=8)
            ax.axis("off")
        if ref is not None:
            axs[i, ncol - 1].imshow(ref, cmap="gray", vmin=0, vmax=255)
            axs[i, ncol - 1].set_title("referencia", fontsize=8)
        for ax in axs[i]:
            ax.axis("off")
    fig.suptitle(nome, fontsize=10)
    fig.savefig(os.path.join(pasta, f"{nome}_filtros.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_metricas(nome, resultados, exps, pasta):
    n = len(exps)
    fig, axs = plt.subplots(2, n, figsize=(4.2 * n, 6.2), squeeze=False,
                            constrained_layout=True)
    for j, (fn, papel, pn, _, params) in enumerate(exps):
        sel = [r for r in resultados["lista"] if r["filtro"] == fn]
        x = [r["p"] for r in sel]
        for i, (chave, nm) in enumerate((("psnr", "PSNR (dB)"), ("ssim", "SSIM"))):
            ax = axs[i, j]
            y = [r[chave] for r in sel]
            ax.plot(x, y, "-o", color="tab:blue")
            ax.axhline(resultados["base"][i], color="gray", ls="--", label="degradada")
            ax.set_xlabel(pn)
            ax.set_ylabel(nm)
            if min(x) > 0 and max(x) / min(x) >= 20:  # parametro que varia em ordens de grandeza
                ax.set_xscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels([rotulo(v) for v in x])
            ax.minorticks_off()
            ax.set_title(f"{fn} ({papel})", fontsize=9)
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"{nome}: metrica x parametro", fontsize=10)
    fig.savefig(os.path.join(pasta, f"{nome}_metricas.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_diferenca(nome, ref, melhor, outro, pasta, crit="SSIM", sufixo=""):
    d = ref.astype(np.int16) - melhor["saida"].astype(np.int16)
    lim = max(float(np.percentile(np.abs(d), 99.5)), 1.0)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    ax[0].imshow(ref, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("referencia")
    ax[1].imshow(melhor["saida"], cmap="gray", vmin=0, vmax=255)
    t = f"melhor ({crit}): {melhor['filtro']} {melhor['pn']}={rotulo(melhor['p'])}"
    ax[1].set_title(t + f"\nPSNR {melhor['psnr']:.2f}  SSIM {melhor['ssim']:.3f}", fontsize=9)
    im = ax[2].imshow(d, cmap="seismic", vmin=-lim, vmax=lim)
    ax[2].set_title("referencia - resultado", fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.suptitle(nome, fontsize=10)
    fig.savefig(os.path.join(pasta, f"{nome}_diferenca{sufixo}.png"), dpi=110,
                bbox_inches="tight")
    plt.close(fig)
    
def main():
    os.makedirs(PASTA_OUT, exist_ok=True)
    linhas_csv = []
    for nome, exps in EXPERIMENTOS.items():
        arq = os.path.join(PASTA_DEG, nome + ".png")
        if not os.path.exists(arq):
            print(f"[aviso] {arq} nao encontrado, pulando")
            continue
        img = carregar(arq)
        arq_ref = achar_referencia(nome)
        ref = carregar(arq_ref) if arq_ref else None
        if ref is not None and ref.shape != img.shape:
            print(f"[aviso] referencia de {nome} com tamanho diferente, ignorada")
            ref = None
        print("=" * 72)
        print(nome, img.shape[::-1], "com referencia" if ref is not None else "SEM referencia")

        base = metricas(ref, img) if ref is not None else (None, None)
        lista = []
        for (fn, papel, pn, func, params) in exps:
            for p in params:
                saida = func(img, p)
                if ref is not None:
                    ps, ss = metricas(ref, saida)
                else:
                    ps, ss = None, None
                lista.append(dict(filtro=fn, papel=papel, pn=pn, p=p, saida=saida,
                                  psnr=ps, ssim=ss))
                msg = f"  {fn:<14}{papel:<12}{pn}={rotulo(p):<7}"
                if ref is not None:
                    msg += f" PSNR {ps:6.2f}  SSIM {ss:.4f}"
                print(msg)
                linhas_csv.append([nome, fn, papel, pn, rotulo(p),
                                   "" if ps is None else round(ps, 4),
                                   "" if ss is None else round(ss, 5),
                                   "" if ref is None else round(base[0], 4),
                                   "" if ref is None else round(base[1], 5)])
        res = {"lista": lista, "base": base}
        fig_filtros(nome, img, ref, res, exps, PASTA_OUT)
        if ref is not None:
            fig_metricas(nome, res, exps, PASTA_OUT)
            melhor = max(lista, key=lambda r: r["ssim"])
            melhor_p = max(lista, key=lambda r: r["psnr"])
            fig_diferenca(nome, ref, melhor, melhor_p, PASTA_OUT, "SSIM", "_ssim")
            fig_diferenca(nome, ref, melhor_p, melhor, PASTA_OUT, "PSNR", "_psnr")
            print(f"  degradada: PSNR {base[0]:.2f}  SSIM {base[1]:.4f}")
            print(f"  melhor por SSIM: {melhor['filtro']} {melhor['pn']}={rotulo(melhor['p'])}"
                  f" (PSNR {melhor['psnr']:.2f}, SSIM {melhor['ssim']:.4f})")
            print(f"  melhor por PSNR: {melhor_p['filtro']} {melhor_p['pn']}={rotulo(melhor_p['p'])}"
                  f" (PSNR {melhor_p['psnr']:.2f}, SSIM {melhor_p['ssim']:.4f})")

    with open(os.path.join(PASTA_OUT, "metricas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["imagem", "filtro", "papel", "parametro", "valor", "psnr", "ssim",
                    "psnr_degradada", "ssim_degradada"])
        w.writerows(linhas_csv)


if __name__ == "__main__":
    main()
