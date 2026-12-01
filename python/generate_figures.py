"""
Generate 300-DPI publication figures for Bellman-Lyapunov FEI manuscript.
(Plotting script only; all theorem certifications live in AST-pure verify_fei_lyapunov.py.)
"""

import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def h2(p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)


def g_func(p):
    return h2(p) / (4.0 * p * (1.0 - p))


def W_rof_2term(p):
    return 6.472 + 6.512 * (g_func(p) - 1.0)


def W_rof_poly2(p):
    v = 4.0 * p * (1.0 - p)
    return 6.469 + 7.839 * (g_func(p) - 1.0) + v * (1.0 - v) * (-2.238 + 2.044 * v)


def W_rodt_poly4(p):
    v = 4.0 * p * (1.0 - p)
    P = -0.7649 + 3.0569 * v - 4.5000 * v**2 + 2.2473 * v**3
    return 1.7539 + 4.1772 * (g_func(p) - 1.0) + v * (1.0 - v) * P


def and2_delta(p1, p2):
    d = 1.0 - p1 * p2
    w10 = p2 * (1.0 - p1) / d
    w01 = p1 * (1.0 - p2) / d
    w11 = (1.0 - p1) * (1.0 - p2) / d
    Hc = -(w10 * np.log2(np.clip(w10, 1e-15, 1)) +
           w01 * np.log2(np.clip(w01, 1e-15, 1)) +
           w11 * np.log2(np.clip(w11, 1e-15, 1)))
    b1 = (1.0 - p1) / d
    b2 = (1.0 - p2) / d
    return b1 * W_rof_2term(p1) + b2 * W_rof_2term(p2) - W_rof_2term(p1 * p2) - Hc


def rodt_delta(p1, p2):
    pout = 0.5 * (p1 + p2)
    V = 4.0 * pout * (1.0 - pout)
    w0 = (p2 - p1) ** 2 / V
    w1a = p1 * (1.0 - p1) / V
    w2a = p2 * (1.0 - p2) / V
    Hc = -(np.where(w0 > 1e-15, w0 * np.log2(np.clip(w0, 1e-15, 1)), 0.0)
           + 2.0 * np.where(w1a > 1e-15, w1a * np.log2(np.clip(w1a, 1e-15, 1)), 0.0)
           + 2.0 * np.where(w2a > 1e-15, w2a * np.log2(np.clip(w2a, 1e-15, 1)), 0.0))
    b0 = w0 + w1a + w2a
    b1 = 2.0 * w1a
    b2 = 2.0 * w2a
    return b0 * 4.257 + b1 * W_rodt_poly4(p1) + b2 * W_rodt_poly4(p2) - W_rodt_poly4(pout) - Hc


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): Tight FEI constant brackets & strict separation
    classes = [
        "Read-Once\nDecision Trees\n(RODT)",
        "Read-Once Formulas\n{AND2, OR2, NOT}\n(ROF)",
        "All 256 3-Bit Gates\n(14 NPN Classes:\nMAJ3, MUX, XOR3...)",
    ]
    y = np.arange(len(classes))

    # Previous best upper bounds
    prev_hi = [9.000, 9.2135, 12.04]
    prev_labels = ["WWW14: 9.00", "Shmalo 2026: 9.21", "OT13: >12"]
    our_lo = [4.2395, 6.4548, 6.4548]
    our_hi = [4.2570, 6.4690, 6.5000]

    # Plot historical gap bars (light gray)
    ax1.barh(y, [p - l for p, l in zip(prev_hi, our_lo)], left=our_lo,
             height=0.45, color="#dce4ef", edgecolor="#7f95b0", linewidth=1.0,
             label="Prior published gap (2011–Nov 2026)")

    # Plot our razor-thin certified brackets (bold crimson/navy)
    for i in range(len(classes)):
        ax1.plot([our_lo[i], our_hi[i]], [y[i], y[i]], color="#b81d24", linewidth=5.5, solid_capstyle="butt",
                 label="Certified bracket (this work)" if i == 0 else None)
        ax1.scatter([our_lo[i]], [y[i]], color="#1f4e79", s=45, zorder=5,
                    label="Lower bound witness" if i == 0 else None)
        ax1.scatter([our_hi[i]], [y[i]], color="#b81d24", s=45, zorder=5,
                    label="Certified Lyapunov upper bound" if i == 0 else None)
        if i == 0:
            ax1.text(prev_hi[i] + 0.15, y[i] + 0.25, prev_labels[i], va="bottom", ha="left", fontsize=8, color="#4a5568")
        else:
            ax1.text(prev_hi[i] + 0.15, y[i], prev_labels[i], va="center", ha="left", fontsize=8, color="#4a5568")

    # Annotate our brackets cleanly with zero overlap
    ax1.text(4.25, -0.32, "[4.2395, 4.257]", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#b81d24")
    ax1.text(6.46, 1.30, "[6.4548, 6.469]", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b81d24")
    ax1.text(6.48, 2.30, "[6.4548, 6.500]", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b81d24")

    # Highlight strict separation band [4.257, 6.4548]
    ax1.axvspan(4.257, 6.4548, color="#fef3c7", alpha=0.55, zorder=0)
    ax1.text(5.356, 0.50, "Strict separation\n> 2.19 bits", ha="center", va="center",
             fontsize=7.8, fontweight="bold", color="#92400e",
             bbox=dict(boxstyle="round,pad=0.20", fc="#fffbeb", ec="#d97706", lw=0.8))

    ax1.set_yticks(y)
    ax1.set_yticklabels(classes)
    ax1.set_xlim(3.5, 14.3)
    ax1.set_ylim(-0.78, 2.75)
    ax1.set_xlabel("Fourier Entropy–Influence constant $C$ (bits)")
    ax1.set_title("(a) Gap Collapse & Strict Class Separation")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), framealpha=0.95, fontsize=7.5)

    # Panel (b): Lyapunov Potentials W(p) vs boundary barrier h2(4p(1-p))/(4p(1-p))
    p = np.linspace(0.015, 0.985, 600)
    v = 4.0 * p * (1.0 - p)
    B_over_V = h2(v) / v
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    ax2.plot(p, W_rof_2term(p), color="#1f4e79", lw=2.0, label=r"ROF 2-term $W_0(p)$ ($C=6.472$)")
    ax2.plot(p, W_rof_poly2(p), color="#0d9488", lw=1.8, ls="--", label=r"ROF $C^\infty$ 4-term $W_{\mathrm{poly}}(p)$ ($C=6.469$)")
    ax2.plot(p, W_rodt_poly4(p), color="#b81d24", lw=2.0, label=r"RODT $C^\infty$ $W_{\mathrm{DT}}(p)$ ($C=4.257$)")
    ax2.plot(p, B_over_V, color="#64748b", lw=1.5, ls=":", label=r"Boundary floor $h_2(4p(1-p))/(4p(1-p))$")

    # Mark Golden-Ratio Bottleneck
    ax2.scatter([1.0 - phi, phi], [6.5759538, 6.5759538], color="#d97706", s=50, zorder=6, marker="D",
                label=r"Golden-ratio floor $W(\phi) \geq 6.57595$")
    ax2.annotate(r"$\phi=\frac{\sqrt{5}-1}{2}$", xy=(phi, 6.57595), xytext=(0.66, 8.7),
                 arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.1), fontsize=8.5, color="#92400e")

    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 15.0)
    ax2.set_xlabel(r"Acceptance probability $p = \Pr[F = 1]$")
    ax2.set_ylabel(r"Lyapunov potential $W(p)$ (bits)")
    ax2.set_title(r"(b) Certified Lyapunov Potentials & Boundary Floor")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", framealpha=0.92, fontsize=7.8)

    plt.tight_layout()
    out_path = FIG_DIR / "fig1_fei_landscape_and_separation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Panel (a): 2D heatmap of log10(Delta_AND2(p1, p2)) for 2-term C=6.472
    g = np.linspace(0.02, 0.98, 220)
    P1, P2 = np.meshgrid(g, g)
    D_and = and2_delta(P1, P2)
    Z1 = np.log10(np.clip(D_and, 1e-5, 100.0))

    im1 = ax1.contourf(P1, P2, Z1, levels=22, cmap="viridis")
    cs1 = ax1.contour(P1, P2, D_and, levels=[0.005, 0.02, 0.1, 0.5, 2.0], colors="white", linewidths=0.7, alpha=0.8)
    ax1.clabel(cs1, inline=True, fontsize=7.5, fmt="%.3g")
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    ax1.scatter([phi], [phi], color="#ef4444", edgecolor="white", s=70, zorder=6, marker="*",
                label=r"Global pinch $(\phi, \phi)$ ($\Delta > 0$)")
    ax1.set_xlabel(r"$p_1$")
    ax1.set_ylabel(r"$p_2$")
    ax1.set_title(r"(a) $\log_{10}\Delta_{\mathrm{AND}_2}(p_1,p_2)$ for 2-Term $W_0$ ($C=6.472$)")
    ax1.legend(loc="lower left", framealpha=0.9)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.set_label(r"$\log_{10}\Delta_{\mathrm{AND}_2}$")

    # Panel (b): 2D heatmap of log10(Delta_RODT(p1, p2)) for smooth deg-4 C=4.255
    D_dt = rodt_delta(P1, P2)
    Z2 = np.log10(np.clip(D_dt, 1e-5, 100.0))
    im2 = ax2.contourf(P1, P2, Z2, levels=22, cmap="magma")
    cs2 = ax2.contour(P1, P2, D_dt, levels=[0.01, 0.05, 0.2, 0.8, 2.0], colors="white", linewidths=0.7, alpha=0.8)
    ax2.clabel(cs2, inline=True, fontsize=7.5, fmt="%.2g")
    ax2.plot([0.02, 0.98], [0.02, 0.98], color="#38bdf8", ls="--", lw=1.0, alpha=0.8, label=r"Diagonal $p_1 = p_2$")
    ax2.set_xlabel(r"$p_1$")
    ax2.set_ylabel(r"$p_2$")
    ax2.set_title(r"(b) $\log_{10}\Delta_{\mathrm{RODT}}(p_1,p_2)$ for $C^\infty$ $W_{\mathrm{DT}}$ ($C=4.257$)")
    ax2.legend(loc="lower right", framealpha=0.9)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.set_label(r"$\log_{10}\Delta_{\mathrm{RODT}}$")

    plt.tight_layout()
    out_path = FIG_DIR / "fig2_lyapunov_slack_surfaces.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
