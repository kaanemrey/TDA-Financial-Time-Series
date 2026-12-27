"""Comparaison de trois complexes sur quatre points et trois rayons."""
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

X = np.array([[-1., 0.], [1., 0.], [0., np.sqrt(3)], [0., -.75]])
NAMES = "ABCD"
RADII = [0.80, 1.02, 1.20]
KINDS = ["Alpha", "Čech", "Vietoris–Rips"]
TOL = 1e-9


def candidates(P):
    """Centres possibles du plus petit disque contenant P."""
    yield from P
    for p, q in combinations(P, 2):
        yield (p + q) / 2
    for p, q, s in combinations(P, 3):
        M = 2 * np.array([q-p, s-p])
        if abs(np.linalg.det(M)) > TOL:
            yield np.linalg.solve(M, [q@q-p@p, s@s-p@p])


def alpha_candidates(X, P):
    """Candidats pour le point le plus proche dans l'intersection de Voronoï."""
    p = P[0]
    A = 2 * (X-p)
    b = np.sum(X*X, axis=1)-p@p
    yield p
    for u, v in zip(A, b):
        if u@u > TOL:
            yield p + (v-u@p)/(u@u)*u
    for i, j in combinations(range(len(X)), 2):
        M = A[[i, j]]
        if abs(np.linalg.det(M)) > TOL:
            yield np.linalg.solve(M, b[[i, j]])


def belongs(X, s, kind, r):
    P = X[list(s)]
    if kind == "Vietoris–Rips":
        return all(np.linalg.norm(p-q) <= 2*r+TOL
                   for p, q in combinations(P, 2))
    if kind == "Čech":
        return any(np.max(np.linalg.norm(P-y, axis=1)) <= r+TOL
                   for y in candidates(P))
    if kind == "Alpha":
        for y in alpha_candidates(X, P):
            d = np.linalg.norm(X-y, axis=1)
            if np.max(d[list(s)]) <= min(d)+TOL and min(d) <= r+TOL:
                return True
        return False
    raise ValueError(kind)


def complex_of(X, kind, r):
    """0-, 1- et 2-simplexes (suffisants pour beta_0 et beta_1)."""
    return [[s for s in combinations(range(len(X)), k+1)
             if belongs(X, s, kind, r)] for k in range(3)]


def boundary(low, high):
    M = np.zeros((len(low), len(high)), dtype=np.uint8)
    for j, s in enumerate(high):
        for t in combinations(s, len(s)-1):
            M[low.index(t), j] = 1
    return M


def rank2(M):
    """Rang sur le corps F_2 par élimination de Gauss."""
    M = M.copy()
    r = 0
    for j in range(M.shape[1]):
        piv = np.flatnonzero(M[r:, j])
        if not len(piv):
            continue
        i = r + piv[0]
        M[[r, i]] = M[[i, r]]
        for i in range(r+1, len(M)):
            if M[i, j]:
                M[i] ^= M[r]
        r += 1
    return r


def invariants(K):
    V, E, F = K
    n0, n1, n2 = map(len, K)
    r1 = rank2(boundary(V, E))
    r2 = rank2(boundary(E, F))
    return n0, n1, n2, r1, r2, n0-r1, n1-r1-r2


def draw_complex(ax, X, K, beta):
    V, E, F = K
    navy = "#173b50"
    for s in F:
        ax.add_patch(Polygon(X[list(s)], closed=True,
                             facecolor="#83cfc3", edgecolor="none",
                             alpha=.9, zorder=1))
    for s in E:
        p, q = X[list(s)]
        ax.plot([p[0], q[0]], [p[1], q[1]], color=navy, lw=1.65, zorder=2)
    ax.scatter(X[:,0], X[:,1], s=21, color=navy, zorder=3)
    offsets = [(-12,0), (12,0), (0,10), (0,-12)]
    for i, (x,y) in enumerate(X):
        ax.annotate(NAMES[i], (x,y), xytext=offsets[i],
                    textcoords="offset points", ha="center", va="center",
                    fontsize=11, color=navy, fontstyle="italic")
    ax.set(xlim=(-1.55, 1.55), ylim=(-1.25, 2.12), aspect="equal")
    ax.axis("off")
    ax.text(.5,-.015, rf"$({beta[0]},{beta[1]})$", transform=ax.transAxes,
            ha="center", va="top", fontsize=13)


def main():
    fig, axes = plt.subplots(3,3,figsize=(8.6,7.8))
    fig.subplots_adjust(left=.19, right=.98, top=.93, bottom=.055,
                        wspace=.02, hspace=.22)
    print("r    Complexe          n0 n1 n2 rg1 rg2 beta0 beta1")
    for i, r in enumerate(RADII):
        for j, kind in enumerate(KINDS):
            K = complex_of(X, kind, r)
            values = invariants(K)
            print(f"{r:.2f} {kind:17s}", *values)
            draw_complex(axes[i,j],X,K,values[-2:])
            if i == 0:
                axes[i,j].set_title(kind, fontsize=14,
                                    color="#173b50", fontweight="bold", pad=10)
        box = axes[i,0].get_position()
        label = (rf"$r={r:.2f}$" + "\n" + rf"$\varepsilon={2*r:.2f}$").replace(".", ",")
        fig.text(.035,(box.y0+box.y1)/2,label, fontsize=13,
                 va="center", ha="left", linespacing=1.6)
        if i < 2:
            next_box = axes[i+1,0].get_position()
            y = (box.y0 + next_box.y1)/2 - .015
            fig.add_artist(plt.Line2D([.03,.97],[y,y],transform=fig.transFigure,
                                     color="#c2cece",linewidth=.7))
    folder = Path(__file__).resolve().parent
    fig.savefig(folder/"visualisation_complexes.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder/"visualisation_complexes.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
