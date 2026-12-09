"""
Parte 1 - Diagnostico antes de filtrar.

Para cada imagem gera UMA figura composta com as 5 ferramentas do enunciado:
  1. inspecao visual (imagem inteira + regiao ampliada)
  2. histograma
  3. espectro de magnitude log(1 + |F|) com fftshift
  4. regioes homogeneas (media e desvio padrao)
  5. perfil de intensidade de uma linha que cruza uma borda
Nenhum filtro e aplicado. Tambem imprime os numeros que vao para o relatorio
e salva um CSV com as estatisticas.

Uso (somente estatisticas das regioes, sem gerar figuras):
    python parte1_diagnostico.py degradadas saida
Para tambem recriar as figuras:
    python parte1_diagnostico.py degradadas saida --imagens
Padrao: degradadas/  ->  saida/parte1/

Para executar somente uma imagem:
    python parte1_diagnostico.py degradadas saida 06
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

GERAR_IMAGENS = "--imagens" in sys.argv
ARGS = [arg for arg in sys.argv[1:] if arg != "--imagens"]
PASTA_IMG = ARGS[0] if len(ARGS) > 0 else "degradadas"
PASTA_OUT = ARGS[1] if len(ARGS) > 1 else os.path.join("saida", "parte1")
if PASTA_OUT in ("saida", "./saida", ".\\saida"):
    PASTA_OUT = os.path.join("saida", "parte1")
SELECAO = ARGS[2] if len(ARGS) > 2 else None

# ----------------------------------------------------------------------------
# CONFIGURACAO POR IMAGEM  (coordenadas em pixels, no formato (linha, coluna))
#   zoom    : (r0, r1, c0, c1)  recorte ampliado (>= 4x)
#   regioes : lista de (nome, r0, r1, c0, c1)  regioes ~constantes, medias diferentes
#   perfil  : (linha, c0, c1)  perfil horizontal que atravessa uma borda
# ----------------------------------------------------------------------------
#   perfil_media_linhas (opcional): numero de linhas vizinhas a promediar para
#       desenhar, alem do perfil cru de uma linha, um perfil "limpo" so para
#       enxergar o degrau sob o ruido (a largura da transicao usa esse perfil).
CONFIG = {
    "01_camera_ruido": {
        "zoom": (60, 124, 100, 164),
        "regioes": [
            ("ceu", 28, 56, 200, 232),
            ("gramado", 132, 164, 200, 232),
            ("casaco", 196, 244, 4, 36),
        ],
        "perfil": (88, 16, 66),
        "perfil_media_linhas": 9,
    },
    "02_moedas_sal_pimenta": {
        "zoom": (60, 124, 20, 84),
        "regioes": [
            ("fundo_esc", 98, 112, 176, 190),
            ("fundo_med", 100, 114, 28, 42),
            ("moeda", 32, 46, 102, 116),
        ],
        "perfil": (94, 74, 110),
    },
    "03_lua_ruido_periodico": {
        "zoom":(16, 80, 28, 92), 
        "regioes": [
            ("esquerda_baixa",150, 200, 10, 60),
            ("direita-meio", 100, 140, 190, 240),
            ("topo-centro", 5, 35, 98, 145),
        ],
        "perfil": (42, 30, 90),
    },
    "04_texto_iluminacao": {
        "zoom": (32, 96, 80, 144),
        "regioes": [
            ("papel_esquerda", 26, 30, 24, 44),
            ("papel_centro", 26, 30, 112, 132),
            ("papel_direita", 26, 30, 210, 230),
        ],
        "perfil": (43, 12, 244),
    },
    "05_tijolos_baixo_contraste": {
        "zoom": (72, 136, 72, 136),
        "regioes": [
            ("interior_tijolo", 80, 88, 80, 88),
            ("junta_vertical", 104, 114, 91, 94),
        ],
        "perfil": (128, 16, 240),
        "perfil_media_linhas": 7,
    },
"06_fantoma_borrado": {
    "zoom": (90, 154, 32, 96),
    "regioes": [
        ("fundo", 24, 52, 24, 52),
        ("corpo", 116, 140, 50, 72),
        ("bulbo", 76, 104, 112, 140),
    ],
    "perfil": (128, 20, 236),
    "perfil_media_linhas": 9,
    "transicao": (108, 136),
},
"07_xadrez_bordas_ruido": {
    "zoom": (10, 74, 10, 74),
    "regioes": [
        ("quadrado_claro", 5, 20, 5, 20),
        ("quadrado_escuro", 5, 20, 30, 45),
        ("quadrado_claro2", 55, 70, 55, 70),
    ],
    "perfil": (87, 8, 192),
    "perfil_media_linhas": 5,
},
   "08_celula_speckle": {
    "zoom": (108, 172, 132, 196),
    "regioes": [
        ("fundo", 28, 60, 28, 60),
        ("citoplasma", 104, 136, 30, 62),
        ("regiao_interna", 116, 148, 148, 180),
    ],
    "perfil": (128, 20, 190),
    "perfil_media_linhas": 7,
},
   "09_desafio_ruido_misto": {
    "zoom": (10, 74, 60, 124),
    "regioes": [
        ("predio_claro", 34, 66, 132, 164),
        ("gramado", 110, 135, 150, 180),
        ("casaco", 155, 190, 5, 30),
    ],
    "perfil": (100, 20, 180),
},
}


def carregar(caminho):
    return np.array(Image.open(caminho).convert("L"))


def espectro_log(img):
    F = np.fft.fftshift(np.fft.fft2(img.astype(float)))
    return np.log1p(np.abs(F))


def estat_regiao(img, r0, r1, c0, c1):
    """media, desvio, desvio ignorando pixels em 0/255, % de pixels em 0/255, N."""
    reg = img[r0:r1, c0:c1].astype(float)
    imp = (reg == 0) | (reg == 255)
    sem = reg[~imp]
    return (reg.mean(), reg.std(ddof=1), sem.std(ddof=1),
            100.0 * imp.mean(), reg.size)


def largura_transicao(perfil):
    """Distancia (em pixels) entre 10% e 90% do degrau, usando o perfil suavizado
    por media movel de 3 pontos apenas para medir (a figura mostra o perfil cru)."""
    p = np.convolve(perfil.astype(float), np.ones(3) / 3, mode="valid")
    if p[:5].mean() > p[-5:].mean():  # degrau descendente: inverte para medir
        p = p[::-1]
    lo, hi = np.percentile(p, 5), np.percentile(p, 95)
    if hi - lo < 1e-6:
        return np.nan
    n = (p - lo) / (hi - lo)
    i10 = np.argmax(n >= 0.1)
    i90 = np.argmax(n >= 0.9)
    return abs(i90 - i10)


def diagnosticar(nome, img, cfg, pasta_out):
    H, W = img.shape
    linhas = []

    # --- numeros globais (histograma) ---
    n = img.size
    p0 = 100.0 * np.sum(img == 0) / n
    p255 = 100.0 * np.sum(img == 255) / n
    info = {
        "imagem": nome,
        "tamanho": f"{W}x{H}",
        "min": int(img.min()),
        "max": int(img.max()),
        "p1": float(np.percentile(img, 1)),
        "p99": float(np.percentile(img, 99)),
        "media": float(img.mean()),
        "desvio": float(img.std()),
        "pct_0": p0,
        "pct_255": p255,
    }

    # --- espectro ---
    S = espectro_log(img)
    cy, cx = H // 2, W // 2
    # Pico mais forte fora da regiao central de baixas frequencias, comparado com a
    # mediana do espectro nessa mesma area (em magnitude LINEAR |F|, nao em log).
    # Ruido periodico gera razoes muito altas; ruido aleatorio gera razao baixa.
    Fmag = np.expm1(S)
    yy, xx = np.ogrid[:H, :W]
    dist = np.hypot(yy - cy, xx - cx)
    fora = dist > 0.08 * min(H, W)
    iy, ix = np.unravel_index(np.argmax(np.where(fora, Fmag, -1)), Fmag.shape)
    info["fft_razao_pico_mediana"] = float(Fmag[fora].max() / np.median(Fmag[fora]))
    info["fft_pos_pico(dy,dx)"] = (int(iy - cy), int(ix - cx))

    # --- regioes ---
    regs = []
    for (nm, r0, r1, c0, c1) in cfg["regioes"]:
        m, s, s_sem, pimp, npx = estat_regiao(img, r0, r1, c0, c1)
        regs.append((nm, r0, r1, c0, c1, m, s, s_sem, pimp, npx))

    # --- perfil ---
    pr, pc0, pc1 = cfg["perfil"]
    perfil = img[pr, pc0:pc1].astype(float)
    k = cfg.get("perfil_media_linhas", 1)
    if k > 1:
        a, b = max(0, pr - k // 2), min(H, pr + k // 2 + 1)
        perfil_medio = img[a:b, pc0:pc1].astype(float).mean(axis=0)
    else:
        perfil_medio = None
    base = perfil_medio if perfil_medio is not None else perfil
    if "transicao" in cfg:  # janela (c0, c1) com UM degrau, para medir a largura
        t0, t1 = cfg["transicao"]
        base = base[t0 - pc0:t1 - pc0]
    info["perfil_largura_10_90"] = float(largura_transicao(base))

    # ====================== FIGURA ======================
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.25)

    # (1a) imagem inteira com marcacoes
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    zr0, zr1, zc0, zc1 = cfg["zoom"]
    ax.add_patch(patches.Rectangle((zc0, zr0), zc1 - zc0, zr1 - zr0,
                                   fill=False, ec="cyan", lw=1.5))
    cores = ["red", "orange", "lime", "magenta"]
    for j, (nm, r0, r1, c0, c1) in enumerate(cfg["regioes"]):
        ax.add_patch(patches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False,
                                       ec=cores[j % 4], lw=1.5))
        ax.text(c0, r0 - 2, nm, color=cores[j % 4], fontsize=8)
    ax.plot([pc0, pc1], [pr, pr], color="yellow", lw=1.5)
    ax.set_title(f"{nome}  ({W}x{H})\nciano=zoom, cores=regioes, amarelo=perfil", fontsize=9)
    ax.axis("off")

    # (1b) zoom
    ax = fig.add_subplot(gs[0, 1])
    zoom = img[zr0:zr1, zc0:zc1]
    fator = max(W, H) / max(zoom.shape)
    ax.imshow(zoom, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(f"Zoom: recorte {zoom.shape[1]}x{zoom.shape[0]} px mostrado "
                 f"em {int(round(256 / max(zoom.shape)))}x (sem interpolacao)", fontsize=9)
    ax.axis("off")

    # (2) histograma
    ax = fig.add_subplot(gs[0, 2])
    cont = np.bincount(img.ravel(), minlength=256)
    ax.bar(np.arange(256), cont, width=1.0, color="0.3")
    ax.set_yscale("log")
    ax.set_xlim(-4, 259)  # margem para as barras de 0 e 255 aparecerem
    ax.set_xlabel("tom de cinza")
    ax.set_ylabel("contagem (escala log)")
    ax.set_title(f"Histograma  |  faixa {info['min']}-{info['max']}  |  "
                 f"0: {cont[0]} px ({p0:.2f}%)  255: {cont[255]} px ({p255:.2f}%)",
                 fontsize=8)
    info["cont_0"], info["cont_255"] = int(cont[0]), int(cont[255])
    info["vizinhos_0"] = int(np.median(cont[1:6]))
    info["vizinhos_255"] = int(np.median(cont[250:255]))

    # (3) espectro
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(S, cmap="gray")
    ax.set_title(f"log(1+|F|)  |  pico/mediana fora do centro (|F| linear) = "
                 f"{info['fft_razao_pico_mediana']:.1f}", fontsize=9)
    ax.axis("off")

    # (4) regioes: texto + tabela
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    txt = "Regioes homogeneas\n\n"
    txt += f"{'regiao':<9}{'media':>7}{'desvio':>8}{'s/imp.':>8}{'%0/255':>8}\n"
    for (nm, r0, r1, c0, c1, m, s, s_sem, pimp, npx) in regs:
        txt += f"{nm:<9}{m:7.1f}{s:8.2f}{s_sem:8.2f}{pimp:8.2f}\n"
    txt += "\ns/imp. = desvio ignorando pixels em 0 e 255"
    ax.text(0, 1, txt, family="monospace", fontsize=9, va="top")
    ax.set_title("Media e desvio padrao", fontsize=9)

    # (5) perfil
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(np.arange(pc0, pc1), perfil, "-o", ms=3, color="k", lw=1,
            label=f"linha {pr} (crua)")
    if perfil_medio is not None:
        ax.plot(np.arange(pc0, pc1), perfil_medio, "-", color="tab:red", lw=1.8,
                label=f"media de {k} linhas (so p/ ver o degrau)")
        ax.legend(fontsize=7, loc="center right")
    ax.set_xlabel(f"coluna (linha {pr})")
    ax.set_ylabel("intensidade")
    ax.set_ylim(0, 255)
    ax.set_title(f"Perfil de intensidade  |  transicao 10-90%: "
                 f"{info['perfil_largura_10_90']:.0f} px", fontsize=9)
    ax.grid(alpha=0.3)

    os.makedirs(pasta_out, exist_ok=True)
    saida = os.path.join(pasta_out, f"{nome}_diagnostico.png")
    fig.savefig(saida, dpi=110, bbox_inches="tight")
    plt.close(fig)

    return info, regs, saida


def main():
    os.makedirs(PASTA_OUT, exist_ok=True)
    linhas_csv = []
    itens = CONFIG.items()
    if SELECAO:
        itens = (
            (nome, cfg)
            for nome, cfg in CONFIG.items()
            if SELECAO in nome
        )

    executou = False
    for nome, cfg in itens:
        executou = True
        caminho = os.path.join(PASTA_IMG, nome + ".png")
        if not os.path.exists(caminho):
            print(f"[aviso] {caminho} nao encontrado, pulando")
            continue
        img = carregar(caminho)
        if not GERAR_IMAGENS:
            print("=" * 70)
            print(nome)
            for (nm, r0, r1, c0, c1) in cfg["regioes"]:
                m, s, s_sem, pimp, npx = estat_regiao(img, r0, r1, c0, c1)
                print(f"  regiao {nm:<16} [{r0}:{r1}, {c0}:{c1}]  media={m:7.2f}  "
                      f"desvio={s:6.2f}  desvio s/imp={s_sem:6.2f}  %0/255={pimp:5.2f}")
                linhas_csv.append([nome, nm, f"{r0}:{r1}", f"{c0}:{c1}", round(m, 2),
                                   round(s, 2), round(s_sem, 2), round(pimp, 2)])
            continue
        info, regs, saida = diagnosticar(nome, img, cfg, PASTA_OUT)

        print("=" * 70)
        print(nome, info["tamanho"])
        print(f"  faixa de tons: {info['min']}-{info['max']}  "
              f"(p1={info['p1']:.0f}, p99={info['p99']:.0f})  "
              f"media={info['media']:.1f}  desvio={info['desvio']:.1f}")
        print(f"  pixels em 0: {info['cont_0']} ({info['pct_0']:.3f}%)  "
              f"mediana dos bins 1-5: {info['vizinhos_0']}")
        print(f"  pixels em 255: {info['cont_255']} ({info['pct_255']:.3f}%)  "
              f"mediana dos bins 250-254: {info['vizinhos_255']}")
        print(f"  FFT: razao pico/mediana (|F| linear, fora do centro)="
              f"{info['fft_razao_pico_mediana']:.1f}  pos(dy,dx)={info['fft_pos_pico(dy,dx)']}")
        for (nm, r0, r1, c0, c1, m, s, s_sem, pimp, npx) in regs:
            print(f"  regiao {nm:<8} [{r0}:{r1}, {c0}:{c1}]  media={m:7.2f}  "
                  f"desvio={s:6.2f}  desvio s/imp={s_sem:6.2f}  %0/255={pimp:5.2f}")
            linhas_csv.append([nome, nm, f"{r0}:{r1}", f"{c0}:{c1}", round(m, 2),
                               round(s, 2), round(s_sem, 2), round(pimp, 2)])
        print(f"  perfil: transicao 10-90% = {info['perfil_largura_10_90']:.0f} px")
        print(f"  figura: {saida}")

    if not executou:
        print(f"[aviso] nenhuma imagem corresponde a selecao '{SELECAO}'")

    with open(os.path.join(PASTA_OUT, "regioes_estatisticas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["imagem", "regiao", "linhas", "colunas", "media", "desvio",
                    "desvio_sem_impulsos", "pct_0_255"])
        w.writerows(linhas_csv)


if __name__ == "__main__":
    main()
