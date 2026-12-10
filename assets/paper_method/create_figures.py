"""Draw four original, paper-ready MOEC method diagrams as PDF, SVG and PNG.

The visual vocabulary deliberately follows academic model diagrams: numbered
stages, dotted insets, circuit wires, expert branches, measurement tiles, and
explicit frozen/trainable icons. Captions remain in README.md.
"""
from __future__ import annotations

from math import cos, pi, sin
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
W, H = 1500, 760
INK = "#24272A"
LINE = "#3D454B"
MUTED = "#66717B"
GRAY = "#F5F7F8"
FROZEN = "#E8F1F7"
FROZEN_DARK = "#47748F"
TRAIN = "#FCE5D1"
TRAIN_DARK = "#B85C37"
OUTPUT = "#E4F2E8"
OUTPUT_DARK = "#4E8B6C"
OBS = "#EEEAF8"
OBS_DARK = "#7363A0"
YELLOW = "#F8E7A9"
RED = "#A85C60"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "savefig.pad_inches": 0,
})


def canvas():
    fig = plt.figure(figsize=(15, 7.6), dpi=240, facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, value, size=13, color=INK, ha="center", weight="normal", style="normal", z=12, **kwargs):
    return ax.text(x, y, value, fontsize=size, color=color, ha=ha, va="center",
                   weight=weight, style=style, linespacing=1.06, zorder=z, **kwargs)


def rect(ax, x, y, w, h, fill=WHITE, edge=LINE, lw=1.25, radius=9, ls="-", z=3):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                           facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(patch)
    return patch


def panel(ax, x, y, w, h):
    return rect(ax, x, y, w, h, fill=WHITE, edge="#87919A", lw=1.5,
                radius=20, ls=(0, (1.8, 2.3)), z=1)


def heading(ax, n, x, y, title, size=17):
    ax.add_patch(Circle((x + 18, y), 17, facecolor=WHITE, edgecolor=INK, linewidth=1.5, zorder=11))
    text(ax, x + 18, y, str(n), 16, INK, weight="bold")
    text(ax, x + 45, y, title, size, INK, "left", "bold")


def arrow(ax, x1, y1, x2, y2, color=LINE, lw=1.5, dashed=False, ms=13, z=8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, linewidth=lw, linestyle="--" if dashed else "-",
                                 connectionstyle="arc3,rad=0", zorder=z))


def route(ax, points, color=LINE, lw=1.35, dashed=False, ms=12):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw,
                ls="--" if dashed else "-", zorder=6)
    arrow(ax, *points[-2], *points[-1], color=color, lw=lw, dashed=dashed, ms=ms)


def snow(ax, x, y, r=11):
    ax.add_patch(Circle((x, y), r + 5, facecolor=WHITE, edgecolor="none", zorder=13))
    for k in range(6):
        a = k * pi / 3
        dx, dy = cos(a), sin(a)
        ax.plot([x, x + r * dx], [y, y + r * dy], color=FROZEN_DARK, lw=1.9, zorder=14)
        px, py = x + r * .69 * dx, y + r * .69 * dy
        for sign in (-1, 1):
            ba = a + pi + sign * pi / 4
            ax.plot([px, px + r * .32 * cos(ba)], [py, py + r * .32 * sin(ba)],
                    color=FROZEN_DARK, lw=1.35, zorder=14)


def flame(ax, x, y, s=14):
    verts = [
        (x, y + s), (x - .88*s, y + .36*s), (x - .48*s, y - .34*s),
        (x - .25*s, y + .08*s), (x + .08*s, y - s),
        (x + .83*s, y - .13*s), (x + .55*s, y + .56*s),
        (x + .26*s, y + s), (x, y + s),
    ]
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * 7 + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="#F6B45E",
                           edgecolor=TRAIN_DARK, linewidth=1.2, zorder=14))
    ax.add_patch(Ellipse((x + 1, y + .48*s), .38*s, .58*s,
                         facecolor=YELLOW, edgecolor="none", zorder=15))


def scissors(ax, x, y, scale=1):
    r = 5 * scale
    for yy in (y - 8 * scale, y + 8 * scale):
        ax.add_patch(Circle((x - 10 * scale, yy), r, fill=False, edgecolor=RED, lw=1.8, zorder=12))
    ax.plot([x - 6*scale, x + 14*scale], [y - 5*scale, y + 10*scale], color=RED, lw=2, zorder=12)
    ax.plot([x - 6*scale, x + 14*scale], [y + 5*scale, y - 10*scale], color=RED, lw=2, zorder=12)
    ax.add_patch(Circle((x + 1*scale, y), 2*scale, facecolor=RED, edgecolor="none", zorder=13))


def card(ax, x, y, w, h, title, sub="", fill=WHITE, icon=None, title_size=13, sub_size=11,
         edge=LINE, dashed=False):
    rect(ax, x, y, w, h, fill, edge, 1.25, 8, "--" if dashed else "-")
    if sub:
        text(ax, x + w/2, y + h*.37, title, title_size)
        text(ax, x + w/2, y + h*.72, sub, sub_size, MUTED)
    else:
        text(ax, x + w/2, y + h/2, title, title_size)
    if icon == "frozen":
        snow(ax, x + 7, y + 6, 9)
    if icon == "train":
        flame(ax, x + 10, y + 5, 11)


def token_strip(ax, x, y, w, h=45, n=7, highlighted=()):
    rect(ax, x, y, w, h, WHITE, LINE, 1.2, 9)
    spacing = w/(n+1)
    for i in range(n):
        ax.add_patch(Circle((x + spacing*(i+1), y + h/2), min(13, h*.28),
                            facecolor=YELLOW if i in highlighted else WHITE,
                            edgecolor=LINE, linewidth=1.1, zorder=5))


def expert(ax, x, y, w, h, name, mode="retained"):
    if mode == "pruned":
        card(ax, x, y, w, h, name, "removed", "#FAFAFA", title_size=14,
             sub_size=11, edge="#9DA4AA", dashed=True)
        ax.plot([x+13, x+w-13], [y+h-15, y+15], color=RED, lw=1.8, zorder=10)
        scissors(ax, x+w+13, y+15, .85)
    elif mode == "bias":
        card(ax, x, y, w, h, name, r"$b_e=\mu_e+\Delta_e$", OUTPUT, title_size=14, sub_size=12)
    else:
        card(ax, x, y, w, h, name, "frozen FFN", FROZEN, "frozen", title_size=14, sub_size=11)


def sum_node(ax, x, y, r=19):
    ax.add_patch(Circle((x, y), r, facecolor=WHITE, edgecolor=LINE, linewidth=1.5, zorder=9))
    ax.plot([x-r*.52, x+r*.52], [y, y], color=LINE, lw=1.4, zorder=10)
    ax.plot([x, x], [y-r*.52, y+r*.52], color=LINE, lw=1.4, zorder=10)


def vector(ax, x, y, w, h, name, color=OUTPUT, accent=OUTPUT_DARK, icon=None, values=None):
    rect(ax, x, y, w, h, color, LINE, 1.2, 8)
    text(ax, x+w/2, y+17, name, 12)
    vals = values or (.45, .80, .59, .90, .35, .65, .52, .75)
    base = y+h-12
    bw = min(10, (w-30)/12)
    gap = (w-28-8*bw)/7
    start = x+14
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((start+i*(bw+gap), base-25*v), bw, 25*v,
                               facecolor=accent, edgecolor="none", zorder=6))
    if icon == "frozen":
        snow(ax, x+8, y+7, 8)


def circuit(ax, x, y, w, h, symbol=r"$U(\theta)$", note="8-qubit PQC", trainable=True):
    rect(ax, x, y, w, h, TRAIN if trainable else FROZEN, LINE, 1.2, 8)
    if trainable:
        flame(ax, x+9, y+7, 10)
    else:
        snow(ax, x+8, y+7, 8)
    compact = h < 80
    tight = h < 65
    left, right = x+22, x+w-22
    ys = ([y+10, y+20, y+30] if tight else [y+13, y+23, y+33]) if compact else [y+22, y+34, y+46]
    gate_size = 12 if compact else 16
    for yy in ys:
        ax.plot([left, right], [yy, yy], color=LINE, lw=.9, zorder=6)
    for col in (.28, .59):
        gx = left + (right-left)*col
        for yy in ys:
            rect(ax, gx-9, yy-gate_size/2, 18, gate_size, WHITE, TRAIN_DARK, .8, 2, z=7)
            text(ax, gx, yy, "R", 6.3, TRAIN_DARK, z=8)
    cx = left+(right-left)*.84
    ax.plot([cx, cx], [ys[0], ys[2]], color=LINE, lw=1, zorder=7)
    for yy in (ys[0],ys[2]):
        ax.add_patch(Circle((cx, yy), 2.7, color=LINE, zorder=8))
    if compact:
        text(ax, x+w/2, y+h-(10 if tight else 13), symbol, 10.5 if tight else 11)
    else:
        text(ax, x+w/2, y+h-30, symbol, 13)
        if note:
            text(ax, x+w/2, y+h-13, note, 9.5, MUTED)


def matrix(ax, x, y, w, h, title, subtitle="", fill=TRAIN, accent=TRAIN_DARK,
           rows=4, cols=7, icon=None, font=12):
    rect(ax, x, y, w, h, fill, LINE, 1.2, 8)
    if icon == "train":
        flame(ax, x+10, y+6, 10)
    elif icon == "frozen":
        snow(ax, x+8, y+6, 8)
    grid_x = x+17
    grid_y = y+26
    gw = min(w*.40, 76)
    gh = min(h-41, 45)
    cell_w, cell_h = gw/cols, gh/rows
    for row in range(rows):
        for col in range(cols):
            alpha = (.18 + .55*((row*5+col*3)%7)/6)
            ax.add_patch(Rectangle((grid_x+col*cell_w,grid_y+row*cell_h),
                                   cell_w-1, cell_h-1, facecolor=accent,
                                   edgecolor=WHITE, linewidth=.3, alpha=alpha, zorder=6))
    tx = x+gw+28+(w-gw-45)/2
    text(ax, tx, y+h*.36, title, font)
    if subtitle:
        text(ax, tx, y+h*.68, subtitle, 10, MUTED)


def pauli_tiles(ax, x, y, letters="IXIZYIII", size=29):
    colors = {"I": WHITE, "X": "#E8EEF7", "Y": "#F3E7EF", "Z": "#E8F1E9"}
    for i, ch in enumerate(letters):
        rect(ax, x+i*(size+3), y, size, size, colors[ch], LINE, .9, 4)
        text(ax, x+i*(size+3)+size/2, y+size/2, ch, 12, weight="bold")


def network(ax, x, y, w, h, title=r"$E_\phi$", subtitle="trainable encoder"):
    rect(ax, x, y, w, h, TRAIN, LINE, 1.2, 8)
    flame(ax, x+9, y+7, 10)
    compact = h < 100
    if compact:
        layers = ((x+34, [y+16,y+27,y+38]), (x+w*.53,[y+13,y+23,y+33,y+43]),
                  (x+w-34,[y+16,y+27,y+38]))
    else:
        layers = ((x+34, [y+21,y+39,y+57]), (x+w*.53,[y+16,y+34,y+52,y+70]),
                  (x+w-34,[y+25,y+43,y+61]))
    for layer_a, layer_b in zip(layers[:-1],layers[1:]):
        for ya in layer_a[1]:
            for yb in layer_b[1]:
                ax.plot([layer_a[0],layer_b[0]], [ya,yb], color="#C69875", lw=.45, zorder=4)
    for xx, ys in layers:
        for yy in ys:
            ax.add_patch(Circle((xx,yy), 3.6, facecolor=WHITE, edgecolor=TRAIN_DARK, lw=.8, zorder=7))
    title_y = y+h-13 if compact and not subtitle else y+h-25 if compact else y+h-29
    text(ax, x+w/2, title_y, title, 11 if compact else 13)
    if subtitle:
        text(ax, x+w/2, y+h-9 if compact else y+h-12, subtitle, 9.5, MUTED)


def legend(ax, y=727):
    entries = ((FROZEN, "frozen / fixed", "frozen"),
               (TRAIN, "trainable", "train"),
               (OUTPUT, "computed / exported", None),
               (OBS, "observable weights", None))
    for i, (fill, title, icon) in enumerate(entries):
        x = 60+i*350
        rect(ax, x, y-10, 26, 21, fill, LINE, .9, 4)
        if icon == "frozen": snow(ax, x+13, y, 7)
        if icon == "train": flame(ax, x+13, y, 7)
        text(ax, x+35, y, title, 11, MUTED, "left")


def figure_1():
    fig, ax = canvas()
    panel(ax, 25, 62, 705, 626)
    panel(ax, 750, 62, 725, 390)
    panel(ax, 750, 472, 725, 216)
    heading(ax, 1, 48, 98, "Pruned MoE layer")
    heading(ax, 2, 773, 98, "Offline bias generation")
    heading(ax, 3, 773, 508, "Training and static deployment")

    token_strip(ax, 230, 144, 310, 48, highlighted=(1,4))
    text(ax, 386, 128, "token hidden states", 11, MUTED)
    arrow(ax, 385, 192, 385, 233)
    card(ax, 290, 237, 190, 66, "original router", "frozen or jointly tuned", FROZEN,
         None, 13, 10)
    ax.plot([385,385],[303,328],color=LINE,lw=1.4,zorder=6)
    ax.plot([160,570],[328,328],color=LINE,lw=1.4,zorder=6)
    for xx in (160,370,570):
        arrow(ax, xx,328,xx,355)
    expert(ax, 95, 359, 130, 70, r"$FFN_1$")
    expert(ax, 305, 359, 130, 70, r"$FFN_2$")
    expert(ax, 505, 359, 130, 70, r"$FFN_e$", "pruned")
    arrow(ax, 570,433,570,464,color=RED,dashed=True)
    expert(ax, 495, 470, 150, 70, r"$bias_e$", "bias")
    route(ax,[(160,429),(160,510),(342,510),(351,543)])
    arrow(ax,370,429,370,533)
    route(ax,[(570,540),(570,557),(386,557)])
    sum_node(ax,370,557)
    text(ax,294,557,"weighted sum",10,MUTED)
    arrow(ax,370,576,370,602)
    token_strip(ax, 230, 606, 310, 47)
    text(ax,560,630,"MoE output",11,MUTED,"left")

    card(ax, 787, 157, 138, 66, "expert mean", r"$\mu_e$ (fixed)", FROZEN, "frozen", 12)
    card(ax, 1285, 157, 155, 66, "replacement", r"$b_e=\mu_e+\Delta_e$", OUTPUT, title_size=12, sub_size=12)
    route(ax,[(925,190),(1252,190),(1281,190)],color=FROZEN_DARK)
    text(ax,1088,166,r"mean initialization: $\Delta_e(0)=0$",10,MUTED)
    card(ax, 787, 310, 120, 82, r"$|0\cdots0\rangle$", "fixed input", FROZEN, "frozen", 13, 10)
    circuit(ax, 940, 291, 170, 117, note="parameterized circuit")
    vector(ax, 1144, 310, 110, 82, r"$q_e$")
    matrix(ax, 1288, 303, 148, 96, r"$W,c$", "", icon="train")
    for a,b in ((907,936),(1110,1140),(1254,1284)):
        arrow(ax,a,352,b,352)
    route(ax,[(1362,303),(1362,255),(1362,227)])
    text(ax,1410,263,r"$\Delta_e$",12)
    text(ax,1112,427,r"fixed anchor $a_e=W^0q_e^0$ preserves $b_e(0)=\mu_e$",11,MUTED)

    token_strip(ax, 784, 550, 144, 39, highlighted=(0,3))
    card(ax, 957, 540, 147, 56, "frozen GLM", "LM loss", FROZEN, "frozen", 12, 10)
    card(ax, 1135, 540, 116, 56, "gradient", r"$\nabla\mathcal{L}$", OUTPUT, title_size=12)
    card(ax, 1282, 540, 156, 56, "update generator", "router if jointly tuned", TRAIN, "train", 10.5, 8.5)
    for a,b in ((928,953),(1104,1131),(1251,1278)):
        arrow(ax,a,568,b,568)
    route(ax,[(1360,596),(1360,638),(1110,638)],color=OUTPUT_DARK,dashed=True)
    matrix(ax, 907, 612, 200, 53, "bias table", r"$\{b_e\}$", OUTPUT, OUTPUT_DARK, 3, 5, font=10.5)
    text(ax,1284,664,"materialize for inference lookup",10,MUTED)
    legend(ax)
    return fig


def figure_2():
    fig, ax = canvas()
    panel(ax, 25, 62, 532, 626)
    panel(ax, 580, 62, 895, 626)
    heading(ax, 1, 48, 98, "Original: one readout per layer")
    heading(ax, 2, 603, 98, "Grouped: expert-specific readouts, shared heads", 16)

    card(ax, 67, 171, 115, 63, r"$|0\cdots0\rangle$", "fixed", FROZEN, "frozen")
    circuit(ax, 216, 147, 175, 110, r"$U_l(\theta_l)$", "one circuit / layer")
    vector(ax, 422, 170, 104, 68, r"$q_l$")
    arrow(ax,182,202,212,202)
    arrow(ax,391,202,418,202)
    text(ax,291,285,r"the same $q_l$ serves every removed expert",11,MUTED)
    route(ax,[(474,238),(474,313),(267,313),(267,330)])
    matrix(ax, 89, 334, 357, 135, r"$W_l,c_l$", r"$8\to N\times2048$", TRAIN, TRAIN_DARK, 7, 14, "train", 15)
    arrow(ax,267,469,267,497)
    ax.plot([110,458],[501,501],color=LINE,lw=1.35,zorder=6)
    for xx in (110,226,342,458):
        ax.plot([xx,xx],[501,510],color=LINE,lw=1.35,zorder=6)
    for i, name in enumerate((r"$\Delta_1$",r"$\Delta_2$",r"$\cdots$",r"$\Delta_N$")):
        card(ax, 63+i*116, 510, 94, 57, name, "", OUTPUT, title_size=15)
    text(ax,290,625,"One large dense map generates all expert offsets.",12,MUTED)

    # Fixed clustering of the STEP mean vectors.
    vector(ax, 616, 156, 113, 72, r"$\mu_{e_1}$", FROZEN, FROZEN_DARK, "frozen",
           (.43,.77,.56,.88,.37,.64,.52,.73))
    vector(ax, 743, 156, 113, 72, r"$\mu_{e_2}$", FROZEN, FROZEN_DARK, "frozen",
           (.47,.75,.59,.84,.40,.66,.54,.70))
    vector(ax, 870, 156, 113, 72, r"$\mu_{e_3}$", FROZEN, FROZEN_DARK, "frozen",
           (.85,.34,.72,.38,.77,.31,.69,.43))
    arrow(ax,987,192,1018,192)
    rect(ax, 1022, 147, 420, 92, GRAY, LINE, 1.15, 10)
    snow(ax,1030,155,8)
    text(ax,1232,167,"balanced cosine grouping",13)
    for cx, label_, fill in ((1103,r"$g(e_1)=1$",OBS),(1228,r"$g(e_2)=1$",OBS),(1353,r"$g(e_3)=2$",YELLOW)):
        rect(ax,cx-52,190,104,34,fill,LINE,.95,7)
        text(ax,cx,207,label_,10.5)
    text(ax,1200,263,"group assignment is fixed; only the selected dense head is shared",11,MUTED)

    rect(ax, 603, 284, 848, 187, WHITE, OBS_DARK, 1.2, 14, (0,(3,3)), z=2)
    text(ax,628,308,"Group 1",13,OBS_DARK,"left","bold")
    for i, yy in enumerate((328,400),1):
        text(ax,628,yy+29,r"$|0\rangle$",10,FROZEN_DARK)
        arrow(ax,650,yy+29,670,yy+29,lw=1.1,ms=10)
        circuit(ax, 674, yy, 171, 59, rf"$U(\theta_{{e_{i}}})$", "", True)
        vector(ax, 877, yy, 115, 59, rf"$q_{{e_{i}}}$", values=(
            (.45,.80,.59,.90,.35,.65,.52,.75) if i==1 else
            (.72,.48,.82,.56,.68,.39,.77,.51)))
        arrow(ax,845,yy+30,873,yy+30)
    matrix(ax, 1060, 340, 171, 91, r"$W_1,c_1$", r"$8\to2048$", TRAIN, TRAIN_DARK, 4, 7, "train")
    route(ax,[(992,358),(1023,358),(1023,366),(1056,366)],color=OBS_DARK)
    route(ax,[(992,430),(1023,430),(1023,407),(1056,407)],color=OBS_DARK)
    card(ax, 1292, 336, 122, 48, r"$\Delta_{e_1}$", fill=OUTPUT, title_size=15)
    card(ax, 1292, 402, 122, 48, r"$\Delta_{e_2}$", fill=OUTPUT, title_size=15)
    route(ax,[(1231,370),(1261,370),(1261,360),(1288,360)])
    route(ax,[(1231,403),(1261,403),(1261,426),(1288,426)])

    rect(ax, 603, 479, 848, 135, WHITE, "#BD9B54", 1.2, 14, (0,(3,3)), z=2)
    text(ax,628,497,"Group 2",13,"#9D803C","left","bold")
    text(ax,628,551,r"$|0\rangle$",10,FROZEN_DARK)
    arrow(ax,650,551,670,551,lw=1.1,ms=10)
    circuit(ax, 674, 515, 171, 72, r"$U(\theta_{e_3})$", "")
    vector(ax, 877, 519, 115, 64, r"$q_{e_3}$",
           values=(.36,.74,.49,.80,.61,.85,.34,.69))
    matrix(ax, 1060, 515, 171, 72, r"$W_2,c_2$", r"$8\to2048$", TRAIN, TRAIN_DARK, 3, 7, "train", 11)
    card(ax, 1292, 527, 122, 48, r"$\Delta_{e_3}$", fill=OUTPUT, title_size=15)
    arrow(ax,845,551,873,551)
    arrow(ax,992,551,1056,551)
    arrow(ax,1231,551,1288,551)
    text(ax,1040,647,r"Each $q_e$ is distinct; $b_e=\mu_e+\Delta_e$ and $\Delta_e(0)=0$.",11,MUTED)
    legend(ax)
    return fig


def figure_3():
    fig, ax = canvas()
    panel(ax, 25, 62, 390, 626)
    panel(ax, 435, 62, 660, 626)
    panel(ax, 1115, 62, 360, 626)
    heading(ax, 1, 48, 98, "Fixed Pauli basis",16)
    heading(ax, 2, 458, 98, "Expert-conditioned observable",16)
    heading(ax, 3, 1138, 98, "Bias recovery",16)

    text(ax,69,158,r"$P_j\in\{I,X,Y,Z\}^{\otimes 8}$",17,INK,"left")
    snow(ax,379,159,10)
    text(ax,69,201,"Example: weight 3",12,MUTED,"left")
    pauli_tiles(ax, 70, 222, "IXIZYIII", 32)
    text(ax,70,286,"non-identity positions",11,MUTED,"left")
    for i, xx in enumerate((70+1*35,70+3*35,70+4*35)):
        ax.add_patch(Circle((xx+16,266),3.5,facecolor=OBS_DARK,edgecolor="none",zorder=8))
    text(ax,70,338,"Number of strings by weight",12,INK,"left")
    counts = ((1,24,35),(2,252,94),(3,1512,205))
    for i,(weight,count,barw) in enumerate(counts):
        yy=374+i*56
        text(ax,70,yy,rf"$w={weight}$",11,INK,"left")
        rect(ax,145,yy-12,barw,23,OBS,OBS_DARK,.8,3)
        text(ax,154+barw,yy,str(count),11,MUTED,"left")
    rect(ax,68,569,303,62,FROZEN,FROZEN_DARK,1,7)
    text(ax,219,592,r"$\mathrm{wt}(P_j)\leq3$",13)
    text(ax,219,614,r"$M=1{,}788$ fixed strings",11,MUTED)

    # Two visually different branches converge at the readout.
    text(ax,470,147,"CLASSICAL BRANCH · expert-specific",10.5,OBS_DARK,"left","bold")
    vector(ax, 470, 170, 116, 82, r"$\mu_e$", FROZEN, FROZEN_DARK, "frozen")
    network(ax, 619, 165, 177, 118, r"$E_\phi$", r"$2048\to32\to8\times16$")
    matrix(ax, 828, 169, 214, 100, r"$A_e$", r"$8\times M$", OBS, OBS_DARK, 6, 12, "train", 14)
    arrow(ax,586,211,615,211)
    arrow(ax,796,211,824,211)

    text(ax,470,333,"QUANTUM BRANCH · layer-shared",10.5,TRAIN_DARK,"left","bold")
    card(ax, 470, 383, 116, 92, r"$|0\cdots0\rangle$", "fixed state", FROZEN, "frozen")
    circuit(ax, 619, 372, 177, 114, r"$U_l(\theta_l)$", "trainable PQC")
    vector(ax, 828, 383, 214, 92, r"$r_j=\langle\psi_l|P_j|\psi_l\rangle$", OUTPUT, OUTPUT_DARK)
    arrow(ax,586,429,615,429)
    arrow(ax,796,429,824,429)
    route(ax,[(1042,221),(1065,221),(1065,315),(1010,315)],color=OBS_DARK)
    route(ax,[(1042,429),(1065,429),(1065,341),(1010,341)],color=OUTPUT_DARK)
    card(ax, 885, 292, 121, 67, "readout", r"$q_e=A_er$", OUTPUT, title_size=12, sub_size=15)
    text(ax,767,546,r"$O_{e,k}=\sum_j A_{e,k,j}P_j$",15)
    text(ax,766,578,"The fixed strings and learned coefficients define the measured observable.",10.5,MUTED)
    text(ax,767,617,"state-vector expectation values (no finite-shot noise)",10.5,MUTED)

    route(ax,[(1006,326),(1105,326),(1105,216),(1161,216)])
    matrix(ax, 1165, 165, 282, 100, r"$W_e,c_e$", r"$8\to2048$", TRAIN, TRAIN_DARK, 5, 10, "train", 14)
    arrow(ax,1306,265,1306,330)
    card(ax, 1146, 334, 301, 73, "expert offset", r"$\Delta_e=W_eq_e+c_e-a_e$", OUTPUT, title_size=12, sub_size=14)
    card(ax, 1146, 439, 301, 73, "static replacement", r"$b_e=\mu_e+\Delta_e$", OUTPUT, title_size=12, sub_size=16)
    arrow(ax,1296,407,1296,435)
    rect(ax,1147,552,300,69,OBS,OBS_DARK,1,8)
    text(ax,1297,578,"fixed initialization anchor",11)
    text(ax,1297,603,r"$a_e=W_e^0q_e^0,\quad \Delta_e(0)=0$",12)
    legend(ax)
    return fig


def figure_4():
    fig, ax = canvas()
    panel(ax, 25, 62, 1450, 626)
    heading(ax, 1, 48, 98, "Shared quantum measurements",16)
    heading(ax, 2, 48, 294, "Expert-conditioned readout",16)
    heading(ax, 3, 1014, 294, "Group-shared recovery",16)

    # Shared resource at the top.
    card(ax, 77, 145, 145, 72, r"$|0\cdots0\rangle$", "fixed state", FROZEN, "frozen")
    circuit(ax, 268, 128, 195, 111, r"$U_l(\theta_l)$", "one state / layer")
    rect(ax, 505, 137, 295, 89, FROZEN, FROZEN_DARK, 1.1, 9)
    snow(ax,516,146,8)
    text(ax,658,151,"fixed Pauli set",10.5,FROZEN_DARK)
    pauli_tiles(ax, 526, 166, "IXIZYIII", 29)
    vector(ax, 824, 144, 249, 78, r"$r_j=\langle\psi_l|P_j|\psi_l\rangle$")
    card(ax, 1154, 144, 255, 79, "fixed grouping", r"$g(e):\mu_e\mapsto\{1,\ldots,G\}$",
         FROZEN, "frozen", 12, 12)
    arrow(ax,222,181,264,181)
    arrow(ax,463,181,501,181)
    arrow(ax,800,181,820,181)

    # Three expert rows use the same measurements. The first two share W_1.
    row_ys = (340,442,544)
    names = (r"$e_1$",r"$e_2$",r"$e_3$")
    colors = (OBS_DARK,OBS_DARK,"#A88942")
    for idx,(yy,name,color) in enumerate(zip(row_ys,names,colors)):
        rect(ax, 55, yy-16, 905, 92, WHITE, color, 1.15, 12, (0,(3,3)), z=2)
        rect(ax, 68, yy+12, 65, 35, OBS if idx<2 else YELLOW, color, 1, 7)
        text(ax,100,yy+30,name,12)
        mean_values = (
            (.43,.77,.56,.88,.37,.64,.52,.73),
            (.47,.75,.59,.84,.40,.66,.54,.70),
            (.85,.34,.72,.38,.77,.31,.69,.43),
        )[idx]
        vector(ax, 152, yy, 112, 63, rf"$\mu_{{e_{idx+1}}}$",
               FROZEN, FROZEN_DARK, values=mean_values)
        network(ax, 300, yy-3, 137, 72, r"$E_\phi$", "")
        matrix(ax, 469, yy-3, 158, 71, rf"$A_{{e_{idx+1}}}$", "", OBS, OBS_DARK, 4, 7, None, 12)
        card(ax, 717, yy, 209, 63, rf"$q_{{e_{idx+1}}}=A_{{e_{idx+1}}}r$", "8-D expert readout",
             OUTPUT, title_size=13, sub_size=10.5)
        arrow(ax,264,yy+31,296,yy+31)
        arrow(ax,437,yy+31,465,yy+31)
        arrow(ax,627,yy+31,713,yy+31,color=OBS_DARK)
    # The q_e=A_e r labels show the shared operand without a wiring bus
    # crossing the expert-to-head paths.
    arrow(ax,948,222,948,245,color=OUTPUT_DARK,lw=1.2,dashed=True,ms=11)
    text(ax,948,260,"same r for every expert",10,OUTPUT_DARK)

    # Fixed group selection gates two dense maps, not a learned group embedding.
    rect(ax, 999, 337, 450, 183, WHITE, OBS_DARK, 1.15, 12, (0,(3,3)), z=2)
    rect(ax, 1040, 344, 225, 29, WHITE, OBS_DARK, .9, 6, z=4)
    text(ax,1053,358,"Group 1: shared head",11,OBS_DARK,"left","bold")
    matrix(ax, 1040, 390, 191, 94, r"$W_1,c_1$", r"$8\to2048$", TRAIN, TRAIN_DARK, 4, 7, "train")
    card(ax, 1293, 371, 130, 52, r"$b_{e_1}$", r"$\mu_{e_1}+\Delta_{e_1}$", OUTPUT, title_size=12, sub_size=10)
    card(ax, 1293, 451, 130, 52, r"$b_{e_2}$", r"$\mu_{e_2}+\Delta_{e_2}$", OUTPUT, title_size=12, sub_size=10)
    route(ax,[(926,371),(1009,371),(1009,417),(1036,417)],color=OBS_DARK)
    route(ax,[(926,473),(1009,473),(1009,458),(1036,458)],color=OBS_DARK)
    route(ax,[(1231,422),(1258,422),(1258,397),(1289,397)])
    route(ax,[(1231,456),(1258,456),(1258,477),(1289,477)])

    rect(ax, 999, 534, 450, 112, WHITE, "#A88942", 1.15, 12, (0,(3,3)), z=2)
    rect(ax, 1040, 540, 120, 26, WHITE, "#A88942", .9, 6, z=4)
    text(ax,1053,553,"Group 2",11,"#9B7E39","left","bold")
    matrix(ax, 1070, 584, 161, 49, r"$W_2,c_2$", "", TRAIN, TRAIN_DARK, 2, 5, "train", 11)
    card(ax, 1293, 580, 130, 52, r"$b_{e_3}$", r"$\mu_{e_3}+\Delta_{e_3}$", OUTPUT, title_size=12, sub_size=10)
    route(ax,[(926,575),(1016,575),(1016,608),(1066,608)],color="#A88942")
    arrow(ax,1231,608,1289,608)
    text(ax,750,661,r"$\Delta_e=W_{g(e)}q_e+c_{g(e)}-a_e,\quad a_e=W_{g(e)}^0q_e^0$  (fixed anchor; $\Delta_e(0)=0$)",11,MUTED)
    legend(ax)
    return fig


def save(fig, stem):
    for extension in ("pdf", "svg", "png"):
        output = HERE / f"{stem}.{extension}"
        fig.savefig(output, format=extension,
                    dpi=240, facecolor=WHITE)
        if extension == "svg":
            output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    figures = (
        ("fig1_recovery_framework", figure_1),
        ("fig2_grouped_pqc", figure_2),
        ("fig3_observable_encoding", figure_3),
        ("fig4_observable_grouped", figure_4),
    )
    for stem, make in figures:
        save(make(), stem)
        print(f"rendered {stem}")

    sheet = Image.new("RGB", (3060, 1570), "#E5EBEE")
    for index, (stem, _) in enumerate(figures):
        with Image.open(HERE / f"{stem}.png") as source:
            thumbnail = source.convert("RGB").resize((1500, 760), Image.Resampling.LANCZOS)
        sheet.paste(thumbnail, (20+(index%2)*1520, 20+(index//2)*780))
    sheet.save(HERE / "preview_all.png", optimize=True)

    archive = HERE / "MOEC_PAPER_METHOD_FIGURES.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=8) as zf:
        for stem, _ in figures:
            for ext in ("pdf", "svg", "png"):
                zf.write(HERE / f"{stem}.{ext}", f"{stem}.{ext}")
        for extra in ("README.md", "create_figures.py", "preview_all.png"):
            zf.write(HERE / extra, extra)
    print(f"packaged {archive.name}")


if __name__ == "__main__":
    main()
