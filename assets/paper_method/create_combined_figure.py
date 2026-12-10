"""Render the manuscript's combined observable-encoding and grouping diagram."""

from create_figures import (
    FROZEN, FROZEN_DARK, INK, LINE, MUTED, OBS, OBS_DARK, OUTPUT,
    OUTPUT_DARK, TRAIN, TRAIN_DARK, arrow, canvas, card, circuit, flame,
    heading, legend, matrix, network, panel, pauli_tiles, rect, route,
    save, snow, text, vector,
)


def combined_figure():
    fig, ax = canvas()
    panel(ax, 24, 54, 1452, 225)
    panel(ax, 24, 300, 938, 390)
    panel(ax, 982, 300, 494, 390)

    heading(ax, 1, 45, 86, "Shared quantum measurement bank", 17)
    card(ax, 70, 151, 140, 78, r"$|0\cdots0\rangle$", "fixed initial state",
         FROZEN, "frozen", 15, 10)
    circuit(ax, 265, 134, 205, 112, r"$U_l(\theta_l)$", "")
    rect(ax, 525, 145, 305, 88, FROZEN, FROZEN_DARK, 1.15, 9)
    text(ax, 677, 159, r"Fixed Pauli basis $\mathcal{P}$", 12, FROZEN_DARK)
    pauli_tiles(ax, 542, 184, "IXIZYIII", 30)
    ax.scatter([542 + i*33 + 15 for i in (1, 3, 4)], [223]*3,
               s=13, color=OBS_DARK, zorder=9)
    snow(ax, 815, 155, 8)
    vector(ax, 890, 150, 270, 78,
           r"$r_{l,j}=\langle\psi_l|P_j|\psi_l\rangle$", OUTPUT, OUTPUT_DARK)
    rect(ax, 1190, 134, 250, 110, FROZEN, FROZEN_DARK, 1.15, 9)
    text(ax, 1210, 152, "Pauli strings by weight", 11,
         FROZEN_DARK, "left", "bold")
    snow(ax, 1425, 145, 7)
    for y, weight, count, width in ((177, 1, 24, 2),
                                    (198, 2, 252, 16),
                                    (219, 3, 1512, 95)):
        text(ax, 1210, y, rf"$w={weight}$", 10.5, INK, "left")
        rect(ax, 1254, y-6, width, 12, OBS, OBS_DARK, .7, 2)
        text(ax, 1417, y, f"{count:,}", 10.5, MUTED, "right")
    for a, b in ((210, 261), (470, 521), (830, 886)):
        arrow(ax, a, 190, b, 190)

    heading(ax, 2, 45, 333, "Expert-conditioned Pauli readout", 16)
    heading(ax, 3, 1000, 333, "Group-shared bias projection", 15.5)
    text(ax, 136, 365, "expert means", 11, FROZEN_DARK)
    text(ax, 330, 365, "shared encoder", 11, TRAIN_DARK)
    text(ax, 544, 365, "observable coefficients", 11, OBS_DARK)
    text(ax, 800, 365, "expert readouts", 11, OUTPUT_DARK)
    text(ax, 1227, 371, "fixed assignment by mean similarity", 10.5, MUTED)

    rows = (
        (397, 1, OBS_DARK, (.45, .72, .55, .81, .39, .66, .52, .70)),
        (490, 2, OBS_DARK, (.48, .70, .58, .77, .42, .63, .55, .68)),
        (583, 3, "#A88942", (.82, .35, .75, .38, .72, .32, .68, .41)),
    )
    for y, e, accent, values in rows:
        rect(ax, 53, y-8, 878, 83, "#FFFFFF", accent, 1.0, 10,
             (0, (3, 3)), z=2)
        vector(ax, 75, y, 123, 66, rf"$\mu_{{l,e_{e}}}$", FROZEN,
               FROZEN_DARK, "frozen", values)
        network(ax, 250, y-2, 160, 70, r"$E_\phi$", "")
        matrix(ax, 462, y-2, 164, 70, rf"$A_{{l,e_{e}}}$", "", OBS,
               OBS_DARK, 4, 7, "train", 12)
        card(ax, 695, y, 210, 66, rf"$q_{{l,e_{e}}}=A_{{l,e_{e}}}r_l$",
             "expert-specific readout", OUTPUT, title_size=13, sub_size=10)
        arrow(ax, 198, y+33, 246, y+33)
        arrow(ax, 410, y+33, 458, y+33)
        arrow(ax, 626, y+33, 691, y+33, OBS_DARK)

    # The shared measurement vector enters each expert readout from above;
    # its bus stays in the gap between the coefficient and readout cards.
    route(ax, [(1025, 228), (1025, 267), (658, 267), (658, 413),
               (691, 413)], color=OUTPUT_DARK, dashed=True)
    for y in (506, 599):
        ax.plot([658, 658], [y-93 if y == 506 else 506, y],
                color=OUTPUT_DARK, lw=1.1, ls="--", zorder=5)
        arrow(ax, 658, y, 691, y, OUTPUT_DARK, 1.1, True, 10)

    rect(ax, 1000, 391, 455, 186, "#FFFFFF", OBS_DARK, 1.15,
         11, (0, (3, 3)), z=2)
    rect(ax, 1015, 383, 115, 28, "#FFFFFF", OBS_DARK, .9, 6, z=4)
    text(ax, 1072, 397, "Group 1", 11, OBS_DARK, weight="bold")
    matrix(ax, 1060, 432, 176, 102, r"$W_{l,1},c_{l,1}$",
           "", TRAIN, TRAIN_DARK, 4, 7, "train", 11)
    card(ax, 1290, 414, 145, 52, r"$b_{l,e_1}$",
         r"$\mu_{l,e_1}+\Delta_{l,e_1}$", OUTPUT, title_size=12, sub_size=10)
    card(ax, 1290, 493, 145, 52, r"$b_{l,e_2}$",
         r"$\mu_{l,e_2}+\Delta_{l,e_2}$", OUTPUT, title_size=12, sub_size=10)
    route(ax, [(905, 430), (1018, 430), (1018, 457), (1056, 457)], OBS_DARK)
    route(ax, [(905, 523), (1028, 523), (1028, 508), (1056, 508)], OBS_DARK)
    route(ax, [(1236, 458), (1260, 458), (1260, 440), (1286, 440)])
    route(ax, [(1236, 508), (1260, 508), (1260, 519), (1286, 519)])

    rect(ax, 1000, 595, 455, 72, "#FFFFFF", "#A88942", 1.15,
         10, (0, (3, 3)), z=2)
    rect(ax, 1015, 583, 115, 28, "#FFFFFF", "#A88942", .9, 6, z=4)
    text(ax, 1072, 597, "Group 2", 11, "#9B7E39", weight="bold")
    matrix(ax, 1143, 603, 151, 53, r"$W_{l,2},c_{l,2}$", "",
           TRAIN, TRAIN_DARK, 2, 5, "train", 10.5)
    card(ax, 1320, 603, 115, 53, r"$b_{l,e_3}$", "", OUTPUT, title_size=12)
    route(ax, [(905, 616), (1098, 616), (1098, 630), (1139, 630)],
          "#A88942")
    arrow(ax, 1294, 630, 1316, 630)

    legend(ax)
    return fig


if __name__ == "__main__":
    save(combined_figure(), "fig2_observable_grouped_combined")
