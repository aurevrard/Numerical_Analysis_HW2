"""LINMA2171 - Homework 2.

Usage (from a terminal):
    python hw2.py 2d      # figures of (2.d)
    python hw2.py 3a      # results and figures of (3.a)
    python hw2.py 3b      # results and figures of (3.b)
    python hw2.py 3c      # results and figures of (3.c)
    python hw2.py all     # everything
"""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================================
# Tools from (2.c) and (2.d)
# =====================================================================
def build_D(N, q):
    """Matrix D_q of the operator Delta^q, of size (N-q) x N."""
    D_q = np.eye(N)                              # Delta^0 = identity
    for i in range(q):
        D_q_ = np.zeros((N - i - 1, N - i))      # matrix of Delta on R^(N-i)
        for j in range(N - i - 1):
            D_q_[j, j] = -1
            D_q_[j, j + 1] = 1
        D_q = D_q_ @ D_q                         # apply one more difference
    return D_q


def build_E(N, S):
    """Diagonal matrix E_S, equal to 1 at the indices of S and 0 elsewhere."""
    E_S = np.zeros((N, N))
    E_S[S, S] = 1
    return E_S


def build_G(N, q, S, epsilon):
    """Matrix G of the inner product <f, g>_q = f^T G g."""
    D_q = build_D(N, q)
    return D_q.T @ D_q + epsilon * build_E(N, S)


def solve_delta(G, k):
    """Function delta_{x_k}, solution of G delta = e_k."""
    e_k = np.zeros(G.shape[0])
    e_k[k] = 1
    return np.linalg.solve(G, e_k)


# =====================================================================
# Data
# =====================================================================
def runge(x):
    """Runge function f(x) = 1 / (1 + 25 x^2)."""
    return 1 / (1 + 25 * x**2)


def build_grid(N):
    """Grid points x_i = (2i - N) / N, for i = 0, ..., N-1."""
    i = np.arange(N)
    return (2 * i - N) / N


# =====================================================================
# Solvers of problem (5), used in (3.a)
# =====================================================================
def solve_kernel(N, q, S, F, lam, eps):
    """Solve (5) through (1.b): s* = sum_i alpha_i delta_{x_i}."""
    G = build_G(N, q, S, eps)
    n = len(S)
    # Only delta_{x_i} for i in S are needed: solve G delta = e_i
    Delta_S = np.linalg.solve(G, np.eye(N)[:, S])   # N x n, column i = delta_{x_i}
    K = Delta_S[S, :]                               # K_ij = <delta_xi, delta_xj>
    alpha = np.linalg.solve(K + lam * np.eye(n), F) # (K + lam I) alpha = F
    s = Delta_S @ alpha                             # s* = sum_i alpha_i delta_{x_i}
    return s, alpha, K


def solve_direct(N, q, S, f, lam, eps):
    """Solve (5) directly through (E_S + lam G) s = E_S f."""
    G = build_G(N, q, S, eps)
    E_S = build_E(N, S)
    return np.linalg.solve(E_S + lam * G, E_S @ f)


# =====================================================================
# (2.d)
# =====================================================================
def run_2d():
    N = 30
    S = [6, 7, 14, 20, 29]
    j = np.arange(N)
    ks = [0, 6, 10, 14]          # boundary, in S, outside S, in S (middle)
    qs = [1, 2, 3]
    eps = 1.0

    # Numerical checks: property (2) and symmetry
    rng = np.random.default_rng(0)
    for q in qs:
        G = build_G(N, q, S, eps)
        Ginv = np.linalg.solve(G, np.eye(N))      # column k = delta_{x_k}
        f = rng.standard_normal(N)
        prop2 = all(np.isclose(Ginv[:, k] @ G @ f, f[k]) for k in range(N))
        sym = np.allclose(Ginv, Ginv.T)
        print(f"q={q}: property (2) holds: {prop2}, "
              f"delta_xk(x_l) = delta_xl(x_k): {sym}, cond(G) = {np.linalg.cond(G):.1e}")

    # Figure 1: several delta_{x_k}, one panel per q
    fig, axes = plt.subplots(1, len(qs), figsize=(15, 4), sharex=True)
    for ax, q in zip(axes, qs):
        G = build_G(N, q, S, eps)
        for k in ks:
            d = solve_delta(G, k)
            d = d / d[k]                          # normalization: delta_{x_k}(x_k) = 1
            label = f"$\\delta_{{x_{{{k}}}}}$" + (" ($k \\in S$)" if k in S else "")
            ax.plot(j, d, marker="o", ms=3, label=label)
        for s in S:
            ax.axvline(s, color="gray", ls=":", lw=0.8)
        ax.set_title(f"$q = {q}$, $\\varepsilon = {eps:g}$")
        ax.set_xlabel("index $j$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$\\delta_{x_k}(x_j)\\,/\\,\\delta_{x_k}(x_k)$")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_2d_deltas.pdf")

    # Figure 2: effect of epsilon
    q, k = 2, 10
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for e in [1.0, 1e-1, 1e-2, 1e-3]:
        d = solve_delta(build_G(N, q, S, e), k)
        axes[0].plot(j, d / d[k], marker="o", ms=3, label=f"$\\varepsilon = {e:g}$")
    for s in S:
        axes[0].axvline(s, color="gray", ls=":", lw=0.8)
    axes[0].set_title(f"Shape of $\\delta_{{x_{{{k}}}}}$ (normalized), $q = {q}$")
    axes[0].set_xlabel("index $j$")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    eps_grid = np.logspace(-8, 1, 40)
    amp = [np.max(np.abs(solve_delta(build_G(N, q, S, e), k))) for e in eps_grid]
    cond = [np.linalg.cond(build_G(N, q, S, e)) for e in eps_grid]
    axes[1].loglog(eps_grid, amp, label=f"$\\max_j |\\delta_{{x_{{{k}}}}}(x_j)|$")
    axes[1].loglog(eps_grid, cond, "--", label="cond$(G)$")
    axes[1].set_xlabel("$\\varepsilon$")
    axes[1].set_title(f"Amplitude of $\\delta_{{x_{{{k}}}}}$ and condition number of $G$, $q = {q}$")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("fig_2d_epsilon.pdf")
    print("Saved fig_2d_deltas.pdf and fig_2d_epsilon.pdf")


# =====================================================================
# (3.a)
# =====================================================================
def run_3a():
    N = 30
    S = [6, 7, 14, 20, 29]
    lam, eps = 1e-3, 1e-3
    x = build_grid(N)
    f = runge(x)
    F = f[S]

    # 1) Both methods give the same solution
    print("Comparison of both methods (N = 30):")
    for q in [1, 2, 3]:
        s_k, alpha, K = solve_kernel(N, q, S, F, lam, eps)
        s_d = solve_direct(N, q, S, f, lam, eps)
        G = build_G(N, q, S, eps)
        E_S = build_E(N, S)
        print(f"  q={q}: max|s_kernel - s_direct| = {np.max(np.abs(s_k - s_d)):.1e}, "
              f"cond(K + lam I) = {np.linalg.cond(K + lam*np.eye(len(S))):.1e}, "
              f"cond(E_S + lam G) = {np.linalg.cond(E_S + lam*G):.1e}")

    # 2) Size of the systems and computation time
    print("\nComputation time (q = 2, n = 5 evenly spread points):")
    for Nb in [100, 400, 1600]:
        Sb = list(np.round(np.linspace(0, Nb - 1, 5)).astype(int))
        fb = runge(build_grid(Nb))
        t0 = time.perf_counter(); solve_kernel(Nb, 2, Sb, fb[Sb], lam, eps); t1 = time.perf_counter()
        solve_direct(Nb, 2, Sb, fb, lam, eps); t2 = time.perf_counter()
        print(f"  N={Nb}: kernel {t1-t0:.3f} s (n systems NxN + one {len(Sb)}x{len(Sb)} system), "
              f"direct {t2-t1:.3f} s (one {Nb}x{Nb} system)")

    # 3) Figure: one column per q, solutions on top, difference below
    fig, axes = plt.subplots(2, 3, figsize=(15, 5.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    for col, q in enumerate([1, 2, 3]):
        s_k, _, _ = solve_kernel(N, q, S, F, lam, eps)    # method of Section 1
        s_d = solve_direct(N, q, S, f, lam, eps)           # direct method

        # Top: Runge function, data and both solutions
        ax = axes[0, col]
        ax.plot(x, f, "k:", label="Runge $f$")
        ax.plot(x, s_d, "-", color="C0", label="direct method")
        ax.plot(x, s_k, "o", color="C1", ms=4, mfc="none", label="method of Section 1")
        ax.plot(x[S], F, "ko", ms=6, label="data")
        ax.set_title(f"$q = {q}$")
        ax.set_ylim(-0.35, 1.1)
        ax.grid(alpha=0.3)

        # Bottom: pointwise difference between both solutions, in log scale
        ax = axes[1, col]
        ax.semilogy(x, np.abs(s_k - s_d) + 1e-18, "-", color="C3", lw=1)
        ax.set_ylim(1e-17, 1e-9)
        ax.set_xlabel("$x$")
        ax.grid(alpha=0.3)

    axes[0, 0].legend(fontsize=8, loc="lower left")
    axes[1, 0].set_ylabel("difference")
    plt.tight_layout()
    plt.savefig("fig_3a.pdf")

    # 4) Figure: condition numbers as functions of q (N = 30)
    fig, ax = plt.subplots(figsize=(6, 4))
    qs = [1, 2, 3, 4, 5]
    cond_small, cond_large, cond_G = [], [], []
    for q in qs:
        _, _, K = solve_kernel(N, q, S, F, lam, eps)
        G = build_G(N, q, S, eps)
        E_S = build_E(N, S)
        cond_small.append(np.linalg.cond(K + lam * np.eye(len(S))))
        cond_large.append(np.linalg.cond(E_S + lam * G))
        cond_G.append(np.linalg.cond(G))
    ax.semilogy(qs, cond_small, "o-", label="method of Section 1: $K + \\lambda I$ ($n \\times n$)")
    ax.semilogy(qs, cond_large, "s-", label="direct method: $E_S + \\lambda G$ ($N \\times N$)")
    ax.semilogy(qs, cond_G, "^--", color="gray", label="$G$, used to build $K$ ($N \\times N$)")
    ax.set_xlabel("$q$")
    ax.set_xticks(qs)
    ax.set_title(f"Condition number ($N = {N}$)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("fig_3a_cond.pdf")
    print("Saved fig_3a.pdf and fig_3a_cond.pdf")


# =====================================================================
# (3.b)
# =====================================================================
def kernel_setup(N, q, S, eps):
    """Part of the method of Section 1 that depends neither on lambda nor on F."""
    G = build_G(N, q, S, eps)
    Delta_S = np.linalg.solve(G, np.eye(N)[:, S])   # column i = delta_{x_i}, i in S
    K = Delta_S[S, :]
    return Delta_S, K


def kernel_solve(Delta_S, K, F, lam):
    """Solve the n x n system of (1.b) and build s*."""
    alpha = np.linalg.solve(K + lam * np.eye(len(F)), F)
    return Delta_S @ alpha


def spread_S(N, n):
    """n indices evenly spread over the grid, boundaries included."""
    return list(np.round(np.linspace(0, N - 1, n)).astype(int))


def run_3b():
    N = 30
    eps = 1e-3
    x = build_grid(N)
    f = runge(x)

    def style(ax, title):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("$x$")
        ax.set_ylim(-0.4, 1.2)
        ax.grid(alpha=0.3)

    # ---------- Figure 1: effect of n (q = 2, lambda = 1e-3) ----------
    q, lam = 2, 1e-3
    ns = [3, 5, 10, 20]
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(ns)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, f, "k:", lw=2, label="Runge $f$")
    for n, c in zip(ns, colors):
        S = spread_S(N, n)
        Delta_S, K = kernel_setup(N, q, S, eps)
        s = kernel_solve(Delta_S, K, f[S], lam)
        axes[0].plot(x, s, "-", color=c, label=f"$n = {n}$")
        axes[0].plot(x[S], f[S], "o", color=c, ms=4)
    style(axes[0], f"Solutions for several $n$ ($q = {q}$, $\\lambda = {lam:g}$)")
    axes[0].legend(fontsize=8)

    n_grid = list(range(q + 1, N + 1))
    err_n = []
    for n in n_grid:
        S = spread_S(N, n)
        Delta_S, K = kernel_setup(N, q, S, eps)
        err_n.append(np.max(np.abs(kernel_solve(Delta_S, K, f[S], lam) - f)))
    axes[1].semilogy(n_grid, err_n, "o-", ms=3)
    axes[1].set_xlabel("$n$")
    axes[1].set_title("Max error on the grid", fontsize=10)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("fig_3b_n.pdf")
    print("Effect of n:", ", ".join(f"n={n}: {e:.3f}" for n, e in zip(n_grid, err_n) if n in ns))

    # ---------- Figure 2: effect of q (n = 10, lambda = 1e-3) ----------
    S = spread_S(N, 10)
    qs_shown = [0,1, 3, 10]
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(qs_shown)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, f, "k:", lw=2, label="Runge $f$")
    for q, c in zip(qs_shown, colors):
        Delta_S, K = kernel_setup(N, q, S, eps)
        axes[0].plot(x, kernel_solve(Delta_S, K, f[S], lam), "-", color=c, label=f"$q = {q}$")
    axes[0].plot(x[S], f[S], "ko", ms=5, label="data")
    style(axes[0], f"Solutions for several $q$ ($n = 10$, $\\lambda = {lam:g}$)")
    axes[0].legend(fontsize=8)

    q_grid = list(range(0, 11))
    err_q = []
    for q in q_grid:
        Delta_S, K = kernel_setup(N, q, S, eps)
        err_q.append(np.max(np.abs(kernel_solve(Delta_S, K, f[S], lam) - f)))
    axes[1].semilogy(q_grid, err_q, "o-", ms=4)
    axes[1].set_xlabel("$q$")
    axes[1].set_xticks(q_grid)
    axes[1].set_title("Max error on the grid ($n = 10$)", fontsize=10)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("fig_3b_q.pdf")
    print("Effect of q:", ", ".join(f"q={q}: {e:.3f}" for q, e in zip(q_grid, err_q)))

    # ---------- Figure 3: effect of lambda (n = 10, q = 2) ----------
    # K is computed once and reused for every lambda, as noted in (3.a)
    q = 2
    Delta_S, K = kernel_setup(N, q, S, eps)
    lams = [1e-6, 1e-1, 1e0, 1e1, 1e2, 1e4]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(lams)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, f, "k:", lw=2, label="Runge $f$")
    for lam, c in zip(lams, colors):
        axes[0].plot(x, kernel_solve(Delta_S, K, f[S], lam), "-", color=c,
                     label=f"$\\lambda = 10^{{{int(np.log10(lam))}}}$")
    axes[0].plot(x[S], f[S], "ko", ms=5, label="data")
    style(axes[0], f"Solutions for several $\\lambda$ ($n = 10$, $q = {q}$)")
    axes[0].legend(fontsize=8)

    lam_grid = np.logspace(-8, 4, 60)
    err_grid, err_data = [], []
    for lam in lam_grid:
        s = kernel_solve(Delta_S, K, f[S], lam)
        err_grid.append(np.max(np.abs(s - f)))        # error on the whole grid
        err_data.append(np.max(np.abs(s[S] - f[S])))  # error at the data points
    axes[1].loglog(lam_grid, err_grid, label="max error on the grid")
    axes[1].loglog(lam_grid, err_data, "--", label="max error at the data")
    axes[1].set_xlabel("$\\lambda$")
    axes[1].set_title("Errors as functions of $\\lambda$", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("fig_3b_lambda.pdf")
    run_3b_placement()

def chebyshev_S(N, n):
    """Indices of the grid closest to n Chebyshev points mapped on [x_0, x_{N-1}]."""
    x = build_grid(N)
    t = np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))      # Chebyshev points in [-1, 1]
    t = x[0] + (t + 1) * (x[-1] - x[0]) / 2                    # mapped on the grid interval
    return sorted(set(int(round(N * (a + 1) / 2)) for a in t)) # closest grid indices


def run_3b_placement():
    """Effect of the placement of the data points, without using any knowledge of f."""
    N, q, lam, eps = 30, 2, 1e-3, 1e-3
    x = build_grid(N)
    f = runge(x)
    rng = np.random.default_rng(0)

    def error(S):
        Delta_S, K = kernel_setup(N, q, S, eps)
        return np.max(np.abs(kernel_solve(Delta_S, K, f[S], lam) - f))

    ns = list(range(3, 21))
    err_uni, err_cheb, err_rand, q25, q75 = [], [], [], [], []
    for n in ns:
        err_uni.append(error(spread_S(N, n)))
        err_cheb.append(error(chebyshev_S(N, n)))
        draws = [error(sorted(rng.choice(N, n, replace=False))) for _ in range(50)]
        err_rand.append(np.median(draws))
        q25.append(np.percentile(draws, 25))
        q75.append(np.percentile(draws, 75))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(ns, err_uni, "o-", ms=3, label="uniform")
    ax.semilogy(ns, err_cheb, "s-", ms=3, label="Chebyshev")
    ax.semilogy(ns, err_rand, "^-", ms=3, label="random (median of 50 draws)")
    ax.fill_between(ns, q25, q75, color="C2", alpha=0.2, label="random (25%-75%)")
    ax.set_xlabel("$n$")
    ax.set_title(f"Max error on the grid ($q = {q}$, $\\lambda = {lam:g}$)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("fig_3b_placement.pdf")
    print("Saved fig_3b_placement.pdf")
    
def run_3c_case(scaled, q=2, lam_c=1e-3, Ns=(20, 40, 80, 160, 320, 640), N_show=(20, 80, 640)):
    """Refine the grid for one choice of lambda and compare with the continuous spline of Chapter C."""
    from scipy.interpolate import make_smoothing_spline, CubicSpline

    x_data = np.linspace(-1, 0.8, 10)   # fixed data positions, on the grid for every N multiple of 10
    y_data = runge(x_data)
    if scaled:
        ref = make_smoothing_spline(x_data, y_data, lam=lam_c)   # cubic smoothing spline (C.17)
        ref_label = "cubic smoothing spline (Section C.6)"
        title = "$\\lambda = \\lambda_c\\, h^{-(2q-1)}$"
        name = "fig_3c_scaled.pdf"
    else:
        ref = CubicSpline(x_data, y_data, bc_type="natural")    # natural cubic spline interpolating the data
        ref_label = "natural cubic spline (Section C.5)"
        title = "$\\lambda$ fixed"
        name = "fig_3c_fixed.pdf"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    gaps = []
    print(f"{'lambda = lambda_c h^-(2q-1)' if scaled else 'fixed lambda'}, q = {q}, lambda_c = {lam_c}")
    for N in Ns:
        x = build_grid(N)
        S = [int(round(N * (xs + 1) / 2)) for xs in x_data]   # indices of the data points on this grid
        h = 2 / N                                             # grid spacing
        lam = lam_c / h**(2*q - 1) if scaled else lam_c       # lambda depending on N, or fixed
        eps = 1e-6 / lam                                      # keeps lambda * eps = 1e-6 for every N
        s = solve_direct(N, q, S, runge(x), lam, eps)
        inside = (x >= x_data[0] - 1e-12) & (x <= x_data[-1] + 1e-12)   # compare on the data interval only
        gap = np.max(np.abs(s - ref(x))[inside])
        gaps.append(gap)
        if N in N_show:
            axes[0].plot(x, s, "-", lw=1, label=f"$N = {N}$")
        print(f"  N = {N:4d}, lambda = {lam:.1e}, max gap with the reference = {gap:.1e}")

    xx = np.linspace(x_data[0], x_data[-1], 400)
    axes[0].plot(xx, ref(xx), "k--", lw=1.2, label=ref_label)
    axes[0].plot(x_data, y_data, "ko", ms=5, label="data")
    axes[0].set_title(title)
    axes[0].set_xlabel("$x$")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    Nref = np.array(Ns, dtype=float)
    axes[1].loglog(Ns, gaps, "o-", label="max gap on $[-1, 0.8]$")
    axes[1].loglog(Nref, gaps[0] * (Nref / Nref[0])**-2, "k:", lw=0.8, label="slope $N^{-2}$")
    axes[1].set_xlabel("$N$")
    axes[1].set_title(f"Gap with the {ref_label}")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(name)
    plt.close(fig)
    print(f"Saved {name}")


def run_3c():
    run_3c_case(scaled=False)   # step 1: refine the grid with a fixed lambda
    run_3c_case(scaled=True)    # step 2: lambda depending on N

# =====================================================================
# Command line
# =====================================================================
PARTS = {"2d": run_2d, "3a": run_3a, "3b": run_3b, "3c": run_3c}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in list(PARTS) + ["all"]:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "all":
        for name, run in PARTS.items():
            print(f"\n===== ({name[0]}.{name[1]}) =====")
            run()
    else:
        PARTS[sys.argv[1]]()