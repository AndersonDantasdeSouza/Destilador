"""
Simulador de coluna de destilação binária contínua
==================================================

Topo:  todo o vapor V1 que sai da coluna vai direto ao condensador. Parte do
       condensado volta à coluna (refluxo L0) e o restante sai como
       destilado (D).
Fundo: o líquido Lf sai da coluna e entra no refervedor; parte vaporiza e volta
       à coluna (reciclo Vf) e o restante é purgado como produto de fundo (B).

Rodar:      streamlit run destilacao_binaria.py
Requisitos: streamlit, numpy, pandas, altair

Hipóteses do modelo
  - regime estacionário, pressão uniforme, estágios de equilíbrio;
  - condensador total; refluxo e destilado no ponto de bolha;
  - refervedor parcial, que vale como um estágio de equilíbrio;
  - vazões calculadas por balanço de energia em cada estágio (não se supõe
    vazão molar constante);
  - calor de mistura desprezado; vapor ideal; líquido por van Laar;
  - perda de calor = fração do calor cedido pelo vapor no refervedor.

Unidades internas: kmol/h, kJ/mol (= MJ/kmol), °C, kPa. Referência de entalpia:
componentes puros, líquidos, a 0 °C.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

AZUL, LARANJA, VERDE, VIOLETA, CINZA = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#a9b4c0"
MAX_ESTAGIOS = 300

# ---------------------------------------------------------------------------
# 1. Propriedades
# ---------------------------------------------------------------------------
# M (kg/kmol); Antoine (mmHg, °C); Tb (°C); cpL e cpV médios (kJ/mol·K);
# lam = calor de vaporização em Tb (kJ/mol)
COMP = {
    "etanol": dict(M=46.068, ant=(8.1122, 1592.864, 226.184), Tb=78.4, cpL=0.1183, cpV=0.0752, lam=39.14),
    "metanol": dict(M=32.042, ant=(8.08097, 1582.271, 239.726), Tb=64.5, cpL=0.0831, cpV=0.0475, lam=35.28),
    "água": dict(M=18.015, ant=(8.07131, 1730.63, 233.426), Tb=100.0, cpL=0.0755, cpV=0.0341, lam=40.65),
    "benzeno": dict(M=78.112, ant=(6.90565, 1211.033, 220.79), Tb=80.1, cpL=0.1397, cpV=0.1023, lam=30.75),
    "tolueno": dict(M=92.138, ant=(6.95464, 1344.8, 219.482), Tb=110.6, cpL=0.1664, cpV=0.1376, lam=33.23),
}
# (volátil, pesado, A12, A21 de van Laar; None = solução ideal)
MISTURAS = {
    "Etanol – água": ("etanol", "água", 1.6798, 0.9227),
    "Metanol – água": ("metanol", "água", 0.8041, 0.5619),
    "Benzeno – tolueno": ("benzeno", "tolueno", None, None),
}
# Vapor d'água saturado, IAPWS-IF97: T (°C), hL e hV (kJ/kg)
VAPOR = np.array([
    (80, 334.95, 2643.01), (90, 376.97, 2659.53), (100, 419.10, 2675.57), (110, 461.36, 2691.07),
    (120, 503.78, 2705.93), (130, 546.39, 2720.09), (140, 589.20, 2733.44), (150, 632.25, 2745.92),
    (160, 675.57, 2757.43), (170, 719.21, 2767.89), (180, 763.19, 2777.22)])


def lam_vapor(t):
    """Calor latente do vapor d'água saturado (kJ/kg)."""
    return float(np.interp(t, VAPOR[:, 0], VAPOR[:, 2]) - np.interp(t, VAPOR[:, 0], VAPOR[:, 1]))


def p_vap(c, t):
    a, b, d = COMP[c]["ant"]
    return 10 ** (a - b / (d + t)) * 0.1333224


class Equilibrio:
    """Curvas de equilíbrio e de entalpia da mistura a uma pressão fixa."""

    def __init__(self, mistura, P):
        self.v, self.p, A, Bv = MISTURAS[mistura]
        self.P = P
        self.x = np.unique(np.concatenate((
            [0.0], np.geomspace(1e-6, 0.02, 250), np.linspace(0.02, 0.98, 900),
            1 - np.geomspace(1e-6, 0.02, 250), [1.0])))
        x, w = self.x, 1 - self.x
        if A is None:
            g1 = g2 = np.ones_like(x)
        else:
            den = A * x + Bv * w
            g1, g2 = np.exp(A * (Bv * w / den) ** 2), np.exp(Bv * (A * x / den) ** 2)
        lo, hi = np.full_like(x, -20.0), np.full_like(x, 220.0)
        for _ in range(60):
            m = (lo + hi) / 2
            baixo = x * g1 * p_vap(self.v, m) + w * g2 * p_vap(self.p, m) < P
            lo, hi = np.where(baixo, m, lo), np.where(baixo, hi, m)
        self.T = (lo + hi) / 2
        self.y = x * g1 * p_vap(self.v, self.T) / P
        self.y[0], self.y[-1] = 0.0, 1.0
        c1, c2 = COMP[self.v], COMP[self.p]
        self.hL = (x * c1["cpL"] + w * c2["cpL"]) * self.T
        y = self.y
        self.hV = (y * (c1["cpL"] * c1["Tb"] + c1["lam"] + c1["cpV"] * (self.T - c1["Tb"]))
                   + (1 - y) * (c2["cpL"] * c2["Tb"] + c2["lam"] + c2["cpV"] * (self.T - c2["Tb"])))
        dif = self.y - x
        i = np.where((dif[1:-1] <= 0) & (x[1:-1] > 0.01))[0]
        self.azeo = float(x[i[0] + 1]) if len(i) else None

    def y_eq(self, x):
        return np.interp(x, self.x, self.y)

    def x_eq(self, y):
        return np.interp(y, self.y, self.x)

    def t_bolha(self, x):
        return np.interp(x, self.x, self.T)

    def t_orvalho(self, y):
        return np.interp(y, self.y, self.T)

    def h(self, x):
        return np.interp(x, self.x, self.hL)

    def H(self, y):
        return np.interp(y, self.y, self.hV)

    def cp(self, x):
        return x * COMP[self.v]["cpL"] + (1 - x) * COMP[self.p]["cpL"]

    def massa(self, x):
        """Massa molar da corrente (kg/kmol)."""
        return x * COMP[self.v]["M"] + (1 - x) * COMP[self.p]["M"]

    def molar(self, w):
        """Fração mássica -> fração molar."""
        a, b = w / COMP[self.v]["M"], (1 - w) / COMP[self.p]["M"]
        return a / (a + b)

    def massica(self, x):
        return x * COMP[self.v]["M"] / self.massa(x)


# ---------------------------------------------------------------------------
# 2. Modelo
# ---------------------------------------------------------------------------
class Inviavel(Exception):
    """A combinação de parâmetros não tem solução física."""


def operacao(eq, x, N, Nz, Nq):
    """Linha de operação: do líquido x que desce ao vapor que sobe.

    N, Nz e Nq são os fluxos líquidos de matéria, de volátil e de energia para
    cima, constantes em cada seção:
        V = L + N ;  V·y = L·x + Nz ;  V·H(y) = L·h(x) + Nq
    """
    x = np.asarray(x, float)
    hx = eq.h(x)
    y = x.copy()
    with np.errstate(all="ignore"):
        for _ in range(60):
            Hy = eq.H(np.clip(y, 0, 1))
            L = (Nq - N * Hy) / (Hy - hx)
            novo = (L * x + Nz) / (L + N)
            if np.nanmax(np.abs(novo - y)) < 1e-12:
                y = novo
                break
            y = novo
        L = (Nq - N * eq.H(np.clip(y, 0, 1))) / (eq.H(np.clip(y, 0, 1)) - hx)
    ruim = ~((L > 0) & (L + N > 0) & np.isfinite(y))
    return np.where(ruim, np.inf, y), L, L + N


def balanco_externo(e, R):
    """Correntes externas e cargas térmicas para a razão de refluxo R = L0/D."""
    eq, F, xF, xD, xB = e["eq"], e["F"], e["xF"], e["xD"], e["xB"]
    D = F * (xF - xB) / (xD - xB)
    B = F - D
    L0 = R * D
    V1 = L0 + D
    hD, HD, hB = float(eq.h(xD)), float(eq.H(xD)), float(eq.h(xB))
    QC = V1 * (HD - hD)
    topo = (D, D * xD, QC + D * hD)
    QR = topo[2] + B * hB - F * e["hF"]
    fundo = (-B, -B * xB, QR - B * hB)
    return dict(B=B, L0=L0, V1=V1, D=D, hD=hD, HD=HD, hB=hB,
                QC=QC, QR=QR, topo=topo, fundo=fundo)


def viavel(e, R):
    """A linha de operação fica abaixo da curva de equilíbrio?"""
    b = balanco_externo(e, R)
    if b["QR"] <= 0:
        return False
    x = e["malha"]
    y = np.minimum(operacao(e["eq"], x, *b["topo"])[0], operacao(e["eq"], x, *b["fundo"])[0])
    return bool(np.all(e["eq"].y_eq(x) - y > 1e-7))


def refluxo_minimo(e):
    """Menor R = L0/D com linha de operação possível (bissecção)."""
    lo, hi = 0.0, 1.0
    while not viavel(e, hi):
        lo, hi = hi, hi * 2
        if hi > 2000:
            raise Inviavel("Não há refluxo capaz de atingir essa separação.")
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if viavel(e, m) else (m, hi)
    return hi


def preparar(mistura, P, F_kg, wF, wD, wB, modo, TF, psi):
    """Converte a entrada para base molar e calcula a entalpia da alimentação."""
    eq = Equilibrio(mistura, P)
    if not wB < wF < wD:
        raise Inviavel("As frações devem obedecer a: fundo < alimentação < destilado.")
    xF, xD, xB = (float(eq.molar(w)) for w in (wF, wD, wB))
    if eq.y_eq(xD) - xD < 1e-4:
        extra = (f" O azeótropo está em {br(100 * eq.massica(eq.azeo), 1)} % em massa."
                 if eq.azeo else "")
        raise Inviavel("O destilado pedido não pode ser obtido por destilação simples." + extra)
    Tb = float(eq.t_bolha(xF))
    if modo == "liq":
        if TF > Tb + 1e-6:
            raise Inviavel(f"A {br(TF, 1)} °C a alimentação já estaria vaporizando (bolha em "
                           f"{br(Tb, 1)} °C). Use a opção de fração vaporizada.")
        hF, Tf = float(eq.cp(xF)) * TF, TF
    else:                                       # flash: z = (1-ψ)x + ψy
        k = np.interp(xF, (1 - psi) * eq.x + psi * eq.y, np.arange(len(eq.x)))
        idx = np.arange(len(eq.x))
        hF = float((1 - psi) * np.interp(k, idx, eq.hL) + psi * np.interp(k, idx, eq.hV))
        Tf = float(np.interp(k, idx, eq.T))
    HF, hs = float(eq.H(xF)), float(eq.h(xF))
    u = np.linspace(0, 1, 500)[1:-1]
    malha = np.unique(np.concatenate((xB + (xD - xB) * u, np.geomspace(xB, xD, 300)[1:-1])))
    return dict(eq=eq, F=F_kg / float(eq.massa(xF)), xF=xF, xD=xD, xB=xB, hF=hF, TF=Tf,
                q=(HF - hF) / (HF - hs), Tbolha=Tb, malha=malha)


def resolver(e, R, Rmin, perda, TV, Tw1, Tw2, ef):
    """Resolve a coluna estágio a estágio, do topo ao refervedor."""
    eq, xB = e["eq"], e["xB"]
    b = balanco_externo(e, R)
    if R <= Rmin * (1 + 1e-9) or b["QR"] <= 0:
        raise Inviavel("O refluxo escolhido é menor que o mínimo para essa separação.")
    est, y, fim, carga = [], e["xD"], False, None
    V = b["V1"]
    for n in range(1, MAX_ESTAGIOS + 1):
        x = float(eq.x_eq(y))
        yr, Lr, Vr = (float(a) for a in operacao(eq, x, *b["topo"]))
        ys, Ls, Vs = (float(a) for a in operacao(eq, x, *b["fundo"]))
        esg = ys <= yr
        if esg and carga is None:
            carga = n                           # estágio de alimentação
        est.append(dict(n=n, x=x, y=y, T=float(eq.t_bolha(x)), V=V, L=Ls if esg else Lr))
        if x <= xB:
            fim = True
            break
        y, V = (ys, Vs) if esg else (yr, Vr)
    if not fim:
        raise Inviavel(f"São necessários mais de {MAX_ESTAGIOS} estágios. Aumente o refluxo.")
    est[-1]["L"] = b["B"]
    # Fração do último estágio, para um número de estágios contínuo
    if len(est) > 1:
        a, c = est[-2]["x"], est[-1]["x"]
        Nt = len(est) - 1 + (a - xB) / (a - c)
    else:
        Nt = 1.0
    # Refervedor, exatamente em xB
    yB, hB, B, QR = float(eq.y_eq(xB)), b["hB"], b["B"], b["QR"]
    HB = float(eq.H(yB))
    Vf = QR / (HB - hB)
    for _ in range(200):
        Lf = Vf + B
        xf = (Vf * yB + B * xB) / Lf
        hf = float(eq.h(xf))
        novo = (QR + B * (hf - hB)) / (HB - hf)
        if abs(novo - Vf) < 1e-12 * Vf:
            Vf = novo
            break
        Vf = novo
    Lf = Vf + B
    xf = (Vf * yB + B * xB) / Lf
    hf = float(eq.h(xf))
    Qv = QR / (1 - perda)                       # calor cedido pelo vapor
    return {**e, **b, "R": R, "Rmin": Rmin, "est": est,
            "N": len(est), "Nt": Nt, "carga": min(carga or len(est), len(est)),
            "Nreal": int(np.ceil(max(Nt - 1, 0) / ef - 1e-9)), "ef": ef,
            "yB": yB, "HB": HB, "Vf": Vf, "Lf": Lf, "xf": xf, "hf": hf, "Qv": Qv, "Qp": Qv - QR,
            "perda": perda, "TV": TV, "lamV": lam_vapor(TV), "S": 1000 * Qv / lam_vapor(TV),
            "Tw1": Tw1, "Tw2": Tw2, "W": 1000 * b["QC"] / (4.18 * (Tw2 - Tw1)),
            "TD": float(eq.t_bolha(e["xD"])), "T1": float(eq.t_orvalho(e["xD"])),
            "TB": float(eq.t_bolha(xB)), "Tf": float(eq.t_bolha(xf))}


# ---------------------------------------------------------------------------
# 3. Formatação
# ---------------------------------------------------------------------------
def br(v, d=1):
    """Número no formato brasileiro: 1.234,5"""
    if not np.isfinite(v):
        return "—"
    return f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def tx(v, d=1):
    """Número brasileiro para LaTeX."""
    return br(v, d).replace(",", "{,}").replace(".", r"\,")


def correntes(r):
    """Todas as correntes: chave -> (nome, kmol/h, fração molar, T, entalpia)."""
    return {
        "F": ("Alimentação (F)", r["F"], r["xF"], r["TF"], r["hF"]),
        "V1": ("Vapor de topo (V₁)", r["V1"], r["xD"], r["T1"], r["HD"]),
        "L0": ("Refluxo, reciclo do topo (L₀)", r["L0"], r["xD"], r["TD"], r["hD"]),
        "D": ("Destilado (D)", r["D"], r["xD"], r["TD"], r["hD"]),
        "Lf": ("Líquido ao refervedor (Lf)", r["Lf"], r["xf"], r["Tf"], r["hf"]),
        "Vf": ("Vapor, reciclo do refervedor (Vf)", r["Vf"], r["yB"], r["TB"], r["HB"]),
        "B": ("Purga líquida do fundo (B)", r["B"], r["xB"], r["TB"], r["hB"]),
    }


# ---------------------------------------------------------------------------
# 4. Animação da coluna (SVG)
# ---------------------------------------------------------------------------
def mistura_cor(c1, c2, f):
    f = min(max(f, 0.0), 1.0)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + f * (y - x)):02x}" for x, y in zip(a, b))


def svg_coluna(r):
    W, H = 1000, 600
    eq = r["eq"]
    kg = {k: v[1] * float(eq.massa(v[2])) for k, v in correntes(r).items()}
    ref = max(kg.values())

    def cor(t):
        return mistura_cor("#6f9fd8", "#d9452b", (t - r["TD"]) / max(r["TB"] - r["TD"], 1e-6))

    def tubo(d, c, vazao, larg=7):
        dur = 0.7 + 2.0 * (1 - min(vazao / ref, 1.0))
        return (f'<path d="{d}" fill="none" stroke="#ffffff" stroke-width="{larg + 5}"/>'
                f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{larg}" stroke-linejoin="round" opacity=".45"/>'
                f'<path class="flow" style="animation-duration:{dur:.2f}s" d="{d}" fill="none" '
                f'stroke="{c}" stroke-width="{larg - 2}" stroke-linejoin="round"/>')

    def seta(x, y, c, dire="d"):
        pts = {"d": f"{x},{y - 8} {x + 12},{y} {x},{y + 8}",
               "e": f"{x},{y - 8} {x - 12},{y} {x},{y + 8}",
               "b": f"{x - 8},{y} {x},{y + 12} {x + 8},{y}",
               "c": f"{x - 8},{y} {x},{y - 12} {x + 8},{y}"}[dire]
        return f'<polygon points="{pts}" fill="{c}"/>'

    def txt(x, y, s, tam=13, peso=400, c="#1f2a37", anc="start"):
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam}" font-weight="{peso}" fill="{c}" '
                f'text-anchor="{anc}">{s}</text>')

    def rotulo(x, y, nome, k, detalhe, anc="start"):
        return (txt(x, y, f"{nome} = {br(kg[k], 0)} kg/h", 13, 700, anc=anc)
                + txt(x, y + 16, detalhe, 12, c="#4a5a6a", anc=anc))

    def pct(x):
        return f"{br(100 * float(eq.massica(x)), 1)} % {eq.v}"

    xe, xd, topo, base = 270, 390, 120, 480
    cx = (xe + xd) / 2
    a, c, t = [], [], []
    ct, cd, cb = cor(r["T1"]), "#3f7fc4", cor(r["TB"])

    # ---- topo ----
    a += [tubo(f"M{cx},{topo - 18} V72 H640 V104", ct, kg["V1"]), seta(640, 98, ct, "b")]
    t += [rotulo(cx + 10, 48, "V₁", "V1", f"{br(r['T1'])} °C")]
    # água de resfriamento
    a += [tubo("M846,130 H716", "#4aa3c7", ref * .6, 5), seta(722, 130, "#4aa3c7", "e")]
    t += [txt(862, 126, f"Água: {br(r['W'] / 1000, 1)} t/h", 13, 700),
          txt(862, 142, f"{br(r['Tw1'], 0)} → {br(r['Tw2'], 0)} °C", 12, c="#4a5a6a")]
    c += [f'<rect x="574" y="110" width="132" height="40" rx="20" fill="#eaf3fb" stroke="#51606f" stroke-width="2.5"/>',
          '<path d="M590,130 l12,-10 12,20 12,-20 12,20 12,-20 12,20 12,-20 12,20 12,-10" fill="none" stroke="#4aa3c7" stroke-width="2"/>']
    t += [txt(566, 126, "Condensador", 13, 700, anc="end"),
          txt(566, 142, f"Q_C = {br(r['QC'] / 3.6, 0)} kW", 12, c="#4a5a6a", anc="end")]
    a += [tubo("M640,150 V192", cd, kg["V1"])]
    c.append(f'<rect x="590" y="186" width="100" height="32" rx="16" fill="#f7f9fc" stroke="#51606f" stroke-width="2.5"/>'
             f'<path d="M592,203 H688 A15,15 0 0 1 674,216 H606 A15,15 0 0 1 592,203 Z" fill="{cd}" opacity=".6"/>')
    a += [tubo(f"M640,218 V250 H428 V140 H{xd + 6}", cd, kg["L0"]), seta(xd + 14, 140, cd, "e"),
          tubo("M640,218 V250 H846", cd, kg["D"]), seta(842, 250, cd)]
    t += [rotulo(438, 274, "L₀", "L0", f"refluxo (reciclo) · R = {br(r['R'], 2)}"),
          rotulo(862, 246, "D", "D", pct(r["xD"]))]

    # ---- fundo ----
    a += [tubo(f"M{cx},{base + 18} V562 H640 V520", cb, kg["Lf"]), seta(640, 528, cb, "c"),
          tubo(f"M640,440 V396 H428 V470 H{xd + 6}", cb, kg["Vf"]), seta(xd + 14, 470, cb, "e"),
          tubo("M846,456 H716", "#d9452b", ref * .6, 5), seta(728, 456, "#d9452b", "e"),
          tubo("M716,496 H846", cb, kg["B"]), seta(842, 496, cb)]
    c.append(f'<rect x="566" y="438" width="150" height="78" rx="22" fill="#f7f9fc" stroke="#51606f" stroke-width="2.5"/>'
             f'<path d="M568,472 H714 V494 A20,20 0 0 1 694,514 H588 A20,20 0 0 1 568,494 Z" fill="{cb}" opacity=".35"/>'
             '<path d="M714,484 H600 a6,6 0 0 0 0,14 H700" fill="none" stroke="#d9452b" stroke-width="4"/>')
    for k in range(5):
        c.append(f'<circle class="bolha" style="animation-delay:{k * .33:.2f}s" cx="{596 + k * 22}" cy="478" '
                 f'r="{2.5 + k % 3}" fill="#fff" stroke="{cb}"/>')
    t += [txt(558, 474, "Refervedor", 13, 700, anc="end"),
          txt(558, 490, f"Q_R = {br(r['QR'] / 3.6, 0)} kW", 12, c="#4a5a6a", anc="end"),
          rotulo(438, 368, "Vf", "Vf", "vapor (reciclo)"),
          txt(cx + 14, 550, f"Lf = {br(kg['Lf'], 0)} kg/h", 13, 700),
          txt(862, 452, f"S = {br(r['S'], 0)} kg/h", 13, 700),
          txt(862, 468, f"vapor a {br(r['TV'], 0)} °C", 12, c="#4a5a6a"),
          rotulo(862, 500, "B", "B", f"purga · {pct(r['xB'])}")]

    # ---- coluna, pratos e alimentação ----
    np_ = max(r["N"] - 1, 1)                    # estágios dentro da coluna
    nd = min(np_, 14)
    fc = min(max((r["carga"] - .5) / np_, .06), .94)
    grad = "".join(f'<stop offset="{i / 10:.1f}" stop-color="{cor(np.interp(i / 10 * (r["N"] - 1) + 1, [s["n"] for s in r["est"]], [s["T"] for s in r["est"]]))}"/>'
                   for i in range(11))
    c.append(f'<defs><linearGradient id="gc" x1="0" y1="0" x2="0" y2="1">{grad}</linearGradient></defs>'
             f'<path d="M{xe},{topo + 12} Q{xe},{topo - 20} {cx},{topo - 20} Q{xd},{topo - 20} {xd},{topo + 12} '
             f'V{base - 12} Q{xd},{base + 20} {cx},{base + 20} Q{xe},{base + 20} {xe},{base - 12} Z" '
             f'fill="#ffffff"/><path d="M{xe},{topo + 12} Q{xe},{topo - 20} {cx},{topo - 20} Q{xd},{topo - 20} {xd},{topo + 12} '
             f'V{base - 12} Q{xd},{base + 20} {cx},{base + 20} Q{xe},{base + 20} {xe},{base - 12} Z" '
             f'fill="url(#gc)" fill-opacity=".38" stroke="#51606f" stroke-width="2.5"/>')
    y0, y1 = topo + 26, base - 22
    for k in range(nd):
        yp = y0 + (y1 - y0) * (k + .5) / nd
        esq = k % 2 == 0
        x1, x2 = (xe + 2, xd - 20) if esq else (xe + 20, xd - 2)
        xv = x2 if esq else x1
        c.append(f'<path d="M{x1},{yp:.1f} H{x2}" stroke="#51606f" stroke-width="2.2"/>'
                 f'<path d="M{xv},{yp - 5:.1f} V{yp + 11:.1f}" stroke="#51606f" stroke-width="2"/>')
        for j in range(3):
            c.append(f'<circle class="bolha2" style="animation-delay:{(j * .5 + k * .23) % 1.5:.2f}s" '
                     f'cx="{xe + 36 + j * 24}" cy="{yp - 3:.1f}" r="2.4" fill="#fff" stroke="#8795a3" stroke-width=".8"/>')
    yf = y0 + (y1 - y0) * fc
    cf = cor(r["TF"])
    a += [tubo(f"M120,{yf:.1f} H{xe - 8}", cf, kg["F"], 9), seta(xe - 12, yf, cf)]
    t += [txt(24, yf - 30, f"F = {br(kg['F'], 0)} kg/h", 13, 700),
          txt(24, yf - 14, f"{pct(r['xF'])} · {br(r['TF'], 0)} °C", 12, c="#4a5a6a"),
          txt(24, yf + 22, f"estágio de alimentação: {r['carga']}", 12, c="#4a5a6a"),
          txt(xe - 12, topo + 8, f"{br(r['est'][0]['T'])} °C", 13, 700, anc="end"),
          txt(xe - 12, base + 4, f"{br(r['est'][max(r['N'] - 2, 0)]['T'])} °C", 13, 700, anc="end"),
          txt(24, 584, f"{r['N']} estágios de equilíbrio, com o refervedor. Desenho esquemático.", 12, c="#6b7a8a")]

    css = ("<style>.flow{stroke-dasharray:12 12;animation:dash 1s linear infinite}"
           "@keyframes dash{to{stroke-dashoffset:-24}}"
           ".bolha{animation:sobe 1.8s ease-in infinite}.bolha2{animation:sobe2 1.5s ease-in infinite}"
           "@keyframes sobe{0%{transform:translateY(0);opacity:0}20%{opacity:1}100%{transform:translateY(-32px);opacity:0}}"
           "@keyframes sobe2{0%{transform:translateY(0);opacity:0}30%{opacity:1}100%{transform:translateY(-13px);opacity:0}}"
           "@media (prefers-reduced-motion:reduce){.flow,.bolha,.bolha2{animation:none}}</style>")
    return (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;'
            f'max-height:600px;display:block;margin:auto;background:#fff;border-radius:8px;font-family:sans-serif">'
            f'{css}<rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(a) + "".join(c) + "".join(t) + "</svg>")


def mostrar_svg(svg, altura):
    html = f"<body style='margin:0'>{svg}</body>"
    if hasattr(st, "iframe"):               # Streamlit recente
        st.iframe(html, height=altura)
    else:                                   # versões anteriores
        import streamlit.components.v1 as components
        components.html(html, height=altura)


# ---------------------------------------------------------------------------
# 5. Gráficos
# ---------------------------------------------------------------------------
EIXO_BR = "replace(replace(replace(datum.label, ',', '_'), '.', ','), '_', '.')"


def eixo(titulo, n=5):
    return alt.Axis(title=titulo, labelExpr=EIXO_BR, tickCount=n)


def linhas(df, x, titulo_x, titulo_y, dec, dec_x=2, cores=None, marca=None, zero=False, altura=280):
    """df longo: x, serie, valor. marca = posição x da linha vertical do caso atual."""
    d = df.copy()
    d["rotulo"] = [br(v, dec) for v in d["valor"]]
    d["rx"] = [br(v, dec_x) for v in d[x]]
    ordem = list(dict.fromkeys(d["serie"]))
    leg = alt.Legend(title=None, orient="top", labelLimit=420) if len(ordem) > 1 else None
    c = alt.Chart(d).encode(
        x=alt.X(f"{x}:Q", axis=eixo(titulo_x, 6), scale=alt.Scale(zero=False, nice=False, padding=12)),
        y=alt.Y("valor:Q", axis=eixo(titulo_y), scale=alt.Scale(zero=zero)),
        color=alt.Color("serie:N", sort=ordem, legend=leg,
                        scale=alt.Scale(domain=ordem, range=(cores or [LARANJA, AZUL, VERDE])[:len(ordem)])),
        tooltip=[alt.Tooltip("rx:N", title=titulo_x), alt.Tooltip("serie:N", title="Série"),
                 alt.Tooltip("rotulo:N", title=titulo_y)])
    g = c.mark_line(strokeWidth=2) + c.mark_point(size=60, filled=True, opacity=1)
    if marca is not None:
        g = alt.Chart(pd.DataFrame({x: [marca]})).mark_rule(
            strokeDash=[5, 4], color="#7a8896", strokeWidth=1.5).encode(x=f"{x}:Q") + g
    return g.properties(height=altura)


def diagrama_mccabe(r):
    """Equilíbrio, linhas de operação, linha q e degraus."""
    eq = r["eq"]
    xs = np.unique(np.concatenate((np.linspace(0, 1, 201), np.geomspace(1e-4, .05, 40))))
    partes = [pd.DataFrame(dict(x=xs, y=eq.y_eq(xs), serie="Equilíbrio"))]
    xo = np.linspace(r["xB"], r["xD"], 400)
    yr = operacao(eq, xo, *r["topo"])[0]
    ys = operacao(eq, xo, *r["fundo"])[0]
    ret, esg = yr < ys, ys <= yr
    partes += [pd.DataFrame(dict(x=xo[ret], y=yr[ret], serie="Operação: retificação")),
               pd.DataFrame(dict(x=xo[esg], y=ys[esg], serie="Operação: esgotamento"))]
    # linha q, da diagonal até a curva de equilíbrio
    q, z = r["q"], r["xF"]
    s = np.linspace(0, 1, 4001)
    if abs(q - 1) < 1e-9:
        lx, ly = np.full_like(s, z), z + s * (1 - z)
    else:
        lx = z + (s * (1 - z) if q > 1 else -s * z)
        ly = q / (q - 1) * lx - z / (q - 1)
    ok = (ly <= eq.y_eq(lx) + 1e-9) & (ly >= 0)
    n = len(s) if ok.all() else int(np.argmin(ok))
    n = max(n, 1)
    partes.append(pd.DataFrame(dict(x=[lx[0], lx[n - 1]], y=[ly[0], ly[n - 1]], serie="Linha q")))
    # degraus
    px, py = [r["xD"]], [r["xD"]]
    for i, k in enumerate(r["est"]):
        px += [k["x"], k["x"]]
        py += [k["y"], r["est"][i + 1]["y"] if i + 1 < r["N"] else max(k["x"], 0)]
    partes.append(pd.DataFrame(dict(x=px, y=py, serie="Estágios")))
    d = pd.concat(partes)
    d["o"] = range(len(d))
    d["tx_"], d["ty_"] = [br(v, 4) for v in d["x"]], [br(v, 4) for v in d["y"]]
    ordem = ["Equilíbrio", "Operação: retificação", "Operação: esgotamento", "Linha q", "Estágios"]
    dom = alt.Scale(domain=[0, 1], nice=False)
    diag = alt.Chart(pd.DataFrame(dict(x=[0, 1], y=[0, 1]))).mark_line(
        color=CINZA, strokeWidth=1, strokeDash=[4, 4]).encode(x=alt.X("x:Q", scale=dom), y=alt.Y("y:Q", scale=dom))
    c = alt.Chart(d).mark_line(strokeWidth=2).encode(
        x=alt.X("x:Q", scale=dom, axis=eixo(f"x, fração molar de {eq.v} no líquido", 10)),
        y=alt.Y("y:Q", scale=dom, axis=eixo(f"y, fração molar de {eq.v} no vapor", 10)),
        order="o:Q",
        color=alt.Color("serie:N", sort=ordem, legend=alt.Legend(title=None, orient="top", columns=3, labelLimit=300),
                        scale=alt.Scale(domain=ordem, range=[AZUL, LARANJA, VERDE, VIOLETA, "#7a8896"])),
        tooltip=[alt.Tooltip("serie:N", title="Curva"), alt.Tooltip("tx_:N", title="x"),
                 alt.Tooltip("ty_:N", title="y")])
    return (diag + c).properties(height=560)


# ---------------------------------------------------------------------------
# 6. Tabelas e equações
# ---------------------------------------------------------------------------
def tabela_correntes(r):
    eq = r["eq"]
    return pd.DataFrame([{
        "Corrente": n, "Vazão (kg/h)": br(f * float(eq.massa(x))), "Vazão (kmol/h)": br(f, 2),
        f"{eq.v.capitalize()} (% massa)": br(100 * float(eq.massica(x)), 2),
        f"{eq.v.capitalize()} (fração molar)": br(x, 4), "T (°C)": br(t, 1),
        "Entalpia (kJ/mol)": br(h, 3)} for n, f, x, t, h in correntes(r).values()]).set_index("Corrente")


def tabela_estagios(r):
    linhas_t = []
    for k in r["est"]:
        n = k["n"]
        obs = "refervedor" if n == r["N"] else ("alimentação" if n == r["carga"] else "")
        linhas_t.append({"Estágio": str(n), "T (°C)": br(k["T"], 2), "x (líquido)": br(k["x"], 4),
                         "y (vapor)": br(k["y"], 4), "L que sai (kmol/h)": br(k["L"], 2),
                         "V que sai (kmol/h)": br(k["V"], 2), "Observação": obs})
    return pd.DataFrame(linhas_t).set_index("Estágio")


def balanco_global(r):
    eq, c = r["eq"], correntes(r)

    def corr(s, k):
        n, f, x, _, h = c[k]
        return (s, n, f * float(eq.massa(x)), f * x * COMP[eq.v]["M"], f, 1000 * f * h)

    lin = [corr("Entra", "F"), ("Entra", "Calor cedido pelo vapor no refervedor", 0, 0, 0, 1000 * r["Qv"]),
           corr("Sai", "D"), corr("Sai", "B"),
           ("Sai", "Calor retirado no condensador (Q_C)", 0, 0, 0, 1000 * r["QC"]),
           ("Sai", "Perdas de calor", 0, 0, 0, 1000 * r["Qp"])]
    tot = [("Σ", nome, *[sum(g[k] for g in lin if g[0] == s) for k in range(2, 6)])
           for nome, s in (("Total que entra", "Entra"), ("Total que sai", "Sai"))]
    return lin, tot


def bloco(*eqs):
    st.latex(r"\begin{aligned}" + r"\\[4pt]".join(eqs) + r"\end{aligned}")


KMOL, MJ = r"\ \mathrm{kmol/h}", r"\ \mathrm{MJ/h}"
LEGENDA = (
    "Em que: $F$ = alimentação, $V_1$ = vapor de topo, que vai todo ao condensador, "
    "$L_0$ = refluxo, $D$ = destilado, $L_f$ = líquido que vai ao refervedor, $V_f$ = vapor "
    "que volta do refervedor, $B$ = purga líquida do fundo, $x$ e $y$ = frações molares do componente "
    "mais volátil no líquido e no vapor, $h$ e $H$ = entalpias do líquido e do vapor, $Q_C$ = calor "
    "retirado no condensador, $Q_R$ = calor útil no refervedor, $Q_v$ = calor cedido pelo vapor de "
    "aquecimento, $S$ = vazão desse vapor, $\\lambda$ = seu calor latente, $p$ = fração de perda.")


def equacoes_processo_total(r):
    st.markdown("#### Equações de balanço do processo total")
    st.markdown("A fronteira envolve a coluna, o condensador e o refervedor. Os reciclos $L_0$ e $V_f$ "
                "são correntes internas e se cancelam.")
    st.markdown("**1. Matéria total**")
    bloco(r"F&=D+B", r"%s&=%s+%s" % tuple(tx(r[k], 3) for k in ("F", "D", "B")),
          r"%s%s&=%s%s" % (tx(r["F"], 3), KMOL, tx(r["D"] + r["B"], 3), KMOL))
    st.markdown(f"**2. Componente mais volátil ({r['eq'].v})**")
    bloco(r"F\,x_F&=D\,x_D+B\,x_B",
          r"%s\times%s&=%s\times%s+%s\times%s" % (tx(r["F"], 3), tx(r["xF"], 4), tx(r["D"], 3),
                                               tx(r["xD"], 4), tx(r["B"], 3), tx(r["xB"], 5)),
          r"%s%s&=%s%s" % (tx(r["F"] * r["xF"], 3), KMOL, tx(r["D"] * r["xD"] + r["B"] * r["xB"], 3), KMOL))
    st.markdown("**3. Destilado e purga do fundo**")
    st.latex(r"D=F\,\frac{x_F-x_B}{x_D-x_B}=%s%s\qquad B=F-D=%s%s" % (
        tx(r["D"], 3), KMOL, tx(r["B"], 3), KMOL))
    st.markdown("**4. Energia total**")
    ent = r["F"] * r["hF"] + r["QR"]
    sai = r["D"] * r["hD"] + r["B"] * r["hB"] + r["QC"]
    bloco(r"F\,h_F+Q_R&=D\,h_D+B\,h_B+Q_C",
          r"%s\times%s+%s&=%s\times%s+%s\times%s+%s" % (
              tx(r["F"], 2), tx(r["hF"], 3), tx(r["QR"]), tx(r["D"], 2), tx(r["hD"], 3),
              tx(r["B"], 2), tx(r["hB"], 3), tx(r["QC"])),
          r"%s%s&=%s%s" % (tx(ent), MJ, tx(sai), MJ))
    st.markdown("**5. Calor do refervedor, isolado do balanço de energia**")
    st.latex(r"Q_R=D\,h_D+B\,h_B+Q_C-F\,h_F=%s%s=%s\ \mathrm{kW}" % (
        tx(r["QR"]), MJ, tx(r["QR"] / 3.6)))
    st.markdown(LEGENDA)
    st.caption("Entalpias em kJ/mol, o mesmo que MJ/kmol. Os valores exibidos estão arredondados; "
               "o cálculo usa todas as casas.")


def passo_a_passo(r):
    eq = r["eq"]
    n3 = lambda k: tx(r[k], 3)
    with st.expander("1. Conversão para base molar", expanded=True):
        m1, m2 = COMP[eq.v]["M"], COMP[eq.p]["M"]
        st.latex(r"x=\frac{w/M_1}{w/M_1+(1-w)/M_2},\qquad M_1=%s,\ M_2=%s\ \mathrm{kg/kmol}" % (tx(m1, 3), tx(m2, 3)))
        for s, k in (("F", "xF"), ("D", "xD"), ("B", "xB")):
            st.latex(r"w_%s=%s\;\Rightarrow\;x_%s=%s" % (s, tx(float(eq.massica(r[k])), 4), s, tx(r[k], 5)))
        st.latex(r"F=\frac{%s\ \mathrm{kg/h}}{%s\ \mathrm{kg/kmol}}=%s%s" % (
            tx(r["F"] * float(eq.massa(r["xF"]))), tx(float(eq.massa(r["xF"])), 3), n3("F"), KMOL))
    with st.expander("2. Condensador e refluxo (reciclo do topo)", expanded=True):
        st.markdown("**Matéria**")
        bloco(r"V_1&=L_0+D", r"%s&=%s+%s" % (n3("V1"), n3("L0"), n3("D")))
        st.latex(r"R=\frac{L_0}{D}=\frac{%s}{%s}=%s\qquad R_{min}=%s\qquad \frac{R}{R_{min}}=%s" % (
            n3("L0"), n3("D"), n3("R"), n3("Rmin"), tx(r["R"] / r["Rmin"], 3)))
        st.markdown("**Energia**")
        bloco(r"V_1 H_1&=(L_0+D)\,h_D+Q_C",
              r"Q_C&=V_1\,(H_1-h_D)=%s\times(%s-%s)=%s%s=%s\ \mathrm{kW}" % (
                  n3("V1"), n3("HD"), n3("hD"), tx(r["QC"]), MJ, tx(r["QC"] / 3.6)))
        st.markdown("**Água de resfriamento**")
        st.latex(r"W=\frac{Q_C}{c_p\,(T_s-T_e)}=\frac{%s\ \mathrm{kJ/h}}{4{,}18\times(%s-%s)}=%s\ \mathrm{kg/h}" % (
            tx(1000 * r["QC"], 0), tx(r["Tw2"]), tx(r["Tw1"]), tx(r["W"], 0)))
    with st.expander("3. Refervedor (reciclo de vapor e purga líquida)", expanded=True):
        st.markdown("**Matéria**")
        bloco(r"L_f&=V_f+B", r"%s&=%s+%s" % (n3("Lf"), n3("Vf"), n3("B")),
              r"L_f\,x_f&=V_f\,y_B+B\,x_B",
              r"%s\times%s&=%s\times%s+%s\times%s" % (n3("Lf"), tx(r["xf"], 5), n3("Vf"), tx(r["yB"], 5),
                                                       n3("B"), tx(r["xB"], 5)))
        st.markdown("$y_B$ está em equilíbrio com $x_B$.")
        st.markdown("**Energia**")
        ent, sai = r["Lf"] * r["hf"] + r["QR"], r["Vf"] * r["HB"] + r["B"] * r["hB"]
        bloco(r"L_f\,h_f+Q_R&=V_f\,H_B+B\,h_B",
              r"%s\times%s+%s&=%s\times%s+%s\times%s" % (n3("Lf"), n3("hf"), tx(r["QR"]), n3("Vf"),
                                                          n3("HB"), n3("B"), n3("hB")),
              r"%s%s&=%s%s" % (tx(ent), MJ, tx(sai), MJ))
        st.markdown("**Vapor de aquecimento**")
        st.latex(r"Q_v=\frac{Q_R}{1-p}=%s%s\qquad S=\frac{Q_v}{\lambda}=\frac{%s\ \mathrm{kJ/h}}{%s\ \mathrm{kJ/kg}}=%s\ \mathrm{kg/h}" % (
            tx(r["Qv"]), MJ, tx(1000 * r["Qv"], 0), tx(r["lamV"]), tx(r["S"])))
        st.latex(r"\text{Razão de reciclo: }\frac{V_f}{B}=%s" % tx(r["Vf"] / r["B"], 3))
    with st.expander("4. Coluna (sem condensador e refervedor)", expanded=True):
        bloco(r"F+L_0+V_f&=V_1+L_f", r"%s+%s+%s&=%s+%s" % tuple(n3(k) for k in ("F", "L0", "Vf", "V1", "Lf")),
              r"%s%s&=%s%s" % (tx(r["F"] + r["L0"] + r["Vf"], 3), KMOL, tx(r["V1"] + r["Lf"], 3), KMOL))
        ent = r["F"] * r["hF"] + r["L0"] * r["hD"] + r["Vf"] * r["HB"]
        sai = r["V1"] * r["HD"] + r["Lf"] * r["hf"]
        bloco(r"F\,h_F+L_0\,h_D+V_f\,H_B&=V_1H_1+L_f\,h_f", r"%s%s&=%s%s" % (tx(ent), MJ, tx(sai), MJ))
    with st.expander("5. Seções da coluna e número de estágios", expanded=True):
        st.markdown("**Retificação** (acima da alimentação), entre os estágios $n$ e $n+1$:")
        bloco(r"V_{n+1}&=L_n+D", r"V_{n+1}\,y_{n+1}&=L_n\,x_n+D\,x_D",
              r"V_{n+1}H_{n+1}&=L_n h_n+D\,h_D+Q_C")
        st.markdown("**Esgotamento** (abaixo da alimentação), entre os estágios $m$ e $m+1$:")
        bloco(r"L_m&=V_{m+1}+B", r"L_m\,x_m&=V_{m+1}\,y_{m+1}+B\,x_B",
              r"L_m h_m+Q_R&=V_{m+1}H_{m+1}+B\,h_B")
        st.markdown("Em cada estágio, $y_n$ e $x_n$ estão em equilíbrio. **Condição da alimentação:**")
        st.latex(r"q=\frac{H_F^{sat}-h_F}{H_F^{sat}-h_F^{sat}}=%s" % n3("q"))
        st.markdown("**Pratos reais**, descontando o refervedor, que já é um estágio:")
        st.latex(r"N_{real}=\frac{N-1}{\eta}=\frac{%s-1}{%s}\;\Rightarrow\;%d\ \text{pratos}" % (
            tx(r["Nt"], 2), tx(r["ef"], 2), r["Nreal"]))
    st.markdown(LEGENDA)
    st.caption("Os valores exibidos estão arredondados; o cálculo usa todas as casas.")


# ---------------------------------------------------------------------------
# 7. Interface
# ---------------------------------------------------------------------------
def simular(p):
    """Prepara, acha o refluxo mínimo e resolve o caso escolhido."""
    e = preparar(p["mistura"], p["P"], p["F"], p["wF"], p["wD"], p["wB"], p["modo"], p["TF"], p["psi"])
    Rmin = refluxo_minimo(e)
    R = p["fator"] * Rmin if p["fator"] else p["R"]
    if R <= Rmin:
        raise Inviavel(f"R = {br(R, 3)} é menor ou igual ao refluxo mínimo, R mín = {br(Rmin, 3)}.")
    util = (p["perda"], p["TV"], p["Tw1"], p["Tw2"], p["ef"])
    return e, Rmin, util, resolver(e, R, Rmin, *util)


def aba_influencia(e, Rmin, util, r):
    st.markdown("Mesma alimentação e mesmas purezas. Só muda o **reciclo de topo**, medido pela razão "
                "de refluxo. A linha tracejada marca o caso atual.")
    f0 = r["R"] / r["Rmin"]
    casos = []
    for f in (1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0):
        try:
            casos.append((f, resolver(e, f * Rmin, Rmin, *util)))
        except Inviavel:
            pass
    if casos:
        def longo(*series):
            return pd.DataFrame([dict(f=f, serie=n, valor=fn(k)) for n, fn in series for f, k in casos])
        c1, c2 = st.columns(2)
        tit = "R / R mín"
        with c1:
            st.markdown("**Estágios de equilíbrio (com refervedor)**")
            st.altair_chart(linhas(longo(("Estágios", lambda k: k["Nt"])), "f", tit, "Estágios", 1, cores=[AZUL], marca=f0, zero=True))
        with c2:
            st.markdown("**Cargas térmicas (kW)**")
            st.altair_chart(linhas(longo(("Refervedor", lambda k: k["QR"] / 3.6), ("Condensador", lambda k: k["QC"] / 3.6)),
                                   "f", tit, "Carga térmica (kW)", 0, marca=f0, zero=True))
        st.table(pd.DataFrame([{
            tit: br(f, 2), "R": br(k["R"], 3), "Estágios": br(k["Nt"], 1), "Pratos reais": str(k["Nreal"]),
            "Q_R (kW)": br(k["QR"] / 3.6, 0), "Q_C (kW)": br(k["QC"] / 3.6, 0), "Vapor S (kg/h)": br(k["S"], 0),
            "Água (t/h)": br(k["W"] / 1000, 1), "Reciclo V_f/B": br(k["Vf"] / k["B"], 3)} for f, k in casos]).set_index(tit))


def main():
    st.set_page_config(page_title="Coluna de destilação", layout="wide")
    st.title("Coluna de destilação binária")
    st.caption("Condensador no topo com refluxo; refervedor no fundo com reciclo de vapor "
               "e purga líquida.")

    with st.sidebar:
        st.header("Parâmetros")
        mistura = st.selectbox("Mistura", list(MISTURAS))
        vol = MISTURAS[mistura][0]
        P = st.number_input("Pressão da coluna (kPa abs)", 50.0, 200.0, 101.325, 5.0, format="%.3f")
        st.subheader("Alimentação")
        F = st.number_input("Vazão F (kg/h)", 10.0, 1_000_000.0, 10_000.0, 500.0)
        wF = st.number_input(f"Teor de {vol} em F (% massa)", 0.5, 99.0, 40.0, 1.0)
        cond = st.radio("Condição da alimentação", ["Líquido, pela temperatura", "Pela fração vaporizada"])
        TF, psi = 25.0, 0.0
        if cond.startswith("Líquido"):
            TF = st.number_input("Temperatura de F (°C)", 0.0, 150.0, 25.0, 5.0)
        else:
            psi = st.number_input("Fração molar vaporizada", 0.0, 1.0, 0.0, 0.1,
                                  help="0 = líquido saturado; 1 = vapor saturado.")
        st.subheader("Produtos")
        wD = st.number_input(f"Teor de {vol} no destilado (% massa)", 1.0, 99.99, 90.0, 1.0)
        wB = st.number_input(f"Teor de {vol} no fundo (% massa)", 0.01, 98.0, 1.0, 0.5)
        st.subheader("Topo: refluxo")
        modo = st.radio("Informar o refluxo por", ["R / R mín", "R = L₀/D"], horizontal=True)
        fator, R = None, None
        if modo == "R / R mín":
            fator = st.number_input("R / R mín", 1.01, 10.0, 1.5, 0.1)
        else:
            R = st.number_input("Razão de refluxo R = L₀/D", 0.01, 200.0, 2.0, 0.1)
        Tw1 = st.number_input("Água: entrada (°C)", 1.0, 60.0, 28.0, 1.0)
        Tw2 = st.number_input("Água: saída (°C)", 2.0, 90.0, 38.0, 1.0)
        st.subheader("Fundo: refervedor")
        TV = st.number_input("Temperatura do vapor de aquecimento (°C)", 80.0, 180.0, 130.0, 5.0)
        perda = st.number_input("Perda de calor (%)", 0.0, 30.0, 0.0, 1.0)
        st.subheader("Pratos")
        ef = st.number_input("Eficiência global dos pratos (%)", 10.0, 100.0, 70.0, 5.0)
        calcular = st.button("Calcular", type="primary")

    atual = dict(mistura=mistura, P=P, F=F, wF=wF / 100, wD=wD / 100, wB=wB / 100,
                 modo="liq" if cond.startswith("Líquido") else "psi", TF=TF, psi=psi, fator=fator, R=R,
                 Tw1=Tw1, Tw2=Tw2, TV=TV, perda=perda / 100, ef=ef / 100)
    if calcular:
        st.session_state["entrada"] = atual
    p = st.session_state.get("entrada")
    if p is None:
        st.info("Defina os parâmetros na barra lateral e clique em **Calcular**.")
        return
    if p != atual:
        st.info("Há parâmetros alterados na barra lateral. Clique em **Calcular** para atualizar.")
    if p["Tw2"] <= p["Tw1"]:
        st.error("A água de resfriamento deve sair mais quente do que entra.")
        return
    try:
        e, Rmin, util, r = simular(p)
    except Inviavel as err:
        st.error(str(err))
        return

    mostrar_svg(svg_coluna(r), 610)
    eq = r["eq"]
    kgD = r["D"] * float(eq.massa(r["xD"]))
    m = st.columns(5)
    m[0].metric("Destilado D (kg/h)", br(kgD))
    m[1].metric("Purga do fundo B (kg/h)", br(r["B"] * float(eq.massa(r["xB"]))))
    m[2].metric("Vapor S (kg/h)", br(r["S"]))
    m[3].metric("R (R mín)", f"{br(r['R'], 2)} ({br(r['Rmin'], 2)})")
    m[4].metric("Estágios | pratos reais", f"{br(r['Nt'], 1)} | {r['Nreal']}")
    if r["TV"] < r["TB"] + 5:
        st.warning(f"O vapor de aquecimento ({br(r['TV'], 0)} °C) está frio demais para o fundo "
                   f"({br(r['TB'])} °C). São necessários pelo menos 5 °C de diferença.")
    if r["Tw2"] > r["TD"] - 3:
        st.warning(f"A água sai quente demais para condensar o topo, que está a {br(r['TD'])} °C.")

    a1, a2, a3, a4 = st.tabs(["Influência do refluxo", "Estágios e McCabe-Thiele",
                              "Balanços globais", "Cálculo passo a passo"])
    with a1:
        aba_influencia(e, Rmin, util, r)
    with a2:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**Diagrama de McCabe-Thiele**")
            st.altair_chart(diagrama_mccabe(r))
        with c2:
            st.markdown("**Temperatura ao longo da coluna (°C)**")
            st.altair_chart(linhas(pd.DataFrame([dict(n=k["n"], serie="T", valor=k["T"]) for k in r["est"]]),
                                   "n", "Estágio, do topo ao fundo", "T (°C)", 1, 0, cores=[LARANJA], altura=230))
            st.markdown("**Vazões entre os estágios (kmol/h)**")
            st.altair_chart(linhas(pd.DataFrame(
                [dict(n=k["n"], serie="Vapor que sobe", valor=k["V"]) for k in r["est"]]
                + [dict(n=k["n"], serie="Líquido que desce", valor=k["L"]) for k in r["est"]]),
                "n", "Estágio, do topo ao fundo", "Vazão (kmol/h)", 1, 0, zero=True, altura=250))
        tab = tabela_estagios(r)
        st.table(tab)
        st.caption("O último degrau costuma passar um pouco da pureza pedida; por isso o número de "
                   "estágios aparece com fração no resumo.")
        st.download_button("Baixar tabela (CSV)", tab.to_csv(sep=";").encode("utf-8-sig"),
                           "destilacao_estagios.csv", "text/csv")
    with a3:
        st.markdown("**Todas as correntes**")
        st.table(tabela_correntes(r))
        st.markdown("**Balanço do conjunto**")
        lin, tot = balanco_global(r)
        st.table(pd.DataFrame([{
            "Sentido": s, "Corrente": n, "Massa (kg/h)": br(a), f"{eq.v.capitalize()} (kg/h)": br(b),
            "Matéria (kmol/h)": br(c, 2), "Energia (kJ/h)": br(d, 0)} for s, n, a, b, c, d in lin + tot]).set_index("Sentido"))
        st.caption(f"Diferença entre entrada e saída: massa {br(abs(tot[0][2] - tot[1][2]), 4)} kg/h; "
                   f"energia {br(abs(tot[0][5] - tot[1][5]), 2)} kJ/h.")
        equacoes_processo_total(r)
    with a4:
        passo_a_passo(r)

    with st.expander("Hipóteses do modelo"):
        st.markdown(
            "- Regime estacionário, pressão uniforme e estágios de equilíbrio.\n"
            "- Todo o vapor de topo vai ao condensador, que é total; refluxo e destilado saem no ponto de bolha.\n"
            "- O refervedor é parcial e vale como um estágio de equilíbrio.\n"
            "- A alimentação entra no estágio ótimo.\n"
            "- As vazões internas vêm do balanço de energia de cada estágio, sem supor vazão molar "
            "constante. Por isso as linhas de operação podem ser levemente curvas.\n"
            "- Equilíbrio por Antoine e van Laar (benzeno–tolueno como solução ideal); vapor ideal. "
            "Os parâmetros de van Laar valem perto de 1 atm.\n"
            "- $c_p$ médios e calor de mistura desprezado. Perdas de calor concentradas no refervedor.")


if __name__ == "__main__":
    main()
