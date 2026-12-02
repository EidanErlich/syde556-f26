"""Data and figures for the PN6 ramp-practice and Practice Test 6 files.

Run from this directory:
    ../../.venv/bin/python make_data.py

Every number quoted in the solution files is either an exact expression
checked by assertion below or a value printed by this script (seed 556).
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nengo
from nengo.utils.ensemble import tuning_curves

warnings.filterwarnings("ignore")

SEED = 556
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_dat(name, header, cols):
    path = os.path.join(OUT_DIR, name)
    data = np.column_stack(cols)
    np.savetxt(path, data, header=header, comments="", fmt="%.6g")


def cconv(a, b):
    return np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)))


def involution(a):
    a = np.asarray(a, dtype=float)
    out = np.empty_like(a)
    out[0] = a[0]
    out[1:] = a[1:][::-1]
    return out


def random_unit_vector(d, rng):
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def random_unitary_vector(d, rng, positive=True):
    """Construct a real (positive-)unitary vector of dimension d.

    If positive=True, DC and Nyquist coefficients are pinned to +1 so that
    fractional powers B^x remain real for all x in R.
    """
    n_coef = d // 2 + 1
    phases = rng.uniform(-np.pi, np.pi, n_coef)
    if positive:
        phases[0] = 0.0
        if d % 2 == 0:
            phases[-1] = 0.0
    else:
        phases[0] = rng.choice([0.0, np.pi])
        if d % 2 == 0:
            phases[-1] = rng.choice([0.0, np.pi])
    return np.fft.irfft(np.exp(1j * phases), n=d)


def bind_power_int(B, k):
    d = len(B)
    if k == 0:
        e0 = np.zeros(d)
        e0[0] = 1.0
        return e0
    if k < 0:
        B = involution(B)
        k = -k
    out = np.zeros(d)
    out[0] = 1.0
    for _ in range(k):
        out = cconv(out, B)
    return out


def bind_power(B, x):
    """Fractional binding B^x via Fourier phases (assumes positive unitary B)."""
    F = np.fft.rfft(B)
    phases = np.angle(F)
    return np.fft.irfft(np.exp(1j * phases * x), n=len(B))


def encode_2d(X, Y, x, y):
    FX = np.fft.rfft(X)
    FY = np.fft.rfft(Y)
    ph = np.angle(FX) * x + np.angle(FY) * y
    return np.fft.irfft(np.exp(1j * ph), n=len(X))


def make_grid_ssps(X, Y, xs, ys):
    """Return array of shape (len(ys), len(xs), d) with S(x, y)."""
    d = len(X)
    px = np.angle(np.fft.rfft(X))  # (n_coef,)
    py = np.angle(np.fft.rfft(Y))  # (n_coef,)
    XX, YY = np.meshgrid(xs, ys)   # (ny, nx)
    phases = XX[..., None] * px + YY[..., None] * py
    return np.fft.irfft(np.exp(1j * phases), n=d, axis=-1)


def decode_grid(vec, grid_ssps, xs, ys):
    sims = np.tensordot(grid_ssps, vec, axes=([-1], [0]))  # (ny, nx)
    idx = np.unravel_index(np.argmax(sims), sims.shape)
    return xs[idx[1]], ys[idx[0]], float(sims[idx]), sims


def check_hand_algebra():
    print("=== HAND ALGEBRA CHECKS ===")
    # 1. d=3 positive unitary shift B = (0, 1, 0)
    B3 = np.array([0.0, 1.0, 0.0])
    F3 = np.fft.fft(B3)
    assert np.allclose(np.abs(F3), 1.0)
    assert np.isclose(F3[0], 1.0)
    B3_half = bind_power(B3, 0.5)
    expected_B3_half = np.array([2.0, 2.0, -1.0]) / 3.0
    assert np.allclose(B3_half, expected_B3_half), B3_half
    assert np.allclose(cconv(B3_half, B3_half), B3)
    assert np.isclose(np.linalg.norm(B3_half), 1.0)
    print("d=3 B=(0,1,0): B^(1/2) =", B3_half, "OK")

    # 2. d=4 positive unitary B = (1/2, -1/2, 1/2, 1/2)
    B4 = np.array([0.5, -0.5, 0.5, 0.5])
    F4 = np.fft.fft(B4)
    assert np.allclose(F4, [1.0, 1j, 1.0, -1j]), F4
    assert np.allclose(cconv(B4, B4), [0.0, 0.0, 1.0, 0.0])
    assert np.allclose(involution(B4), [0.5, 0.5, 0.5, -0.5])
    assert np.allclose(cconv(B4, involution(B4)), [1.0, 0.0, 0.0, 0.0])
    B4_half = bind_power(B4, 0.5)
    expected_B4_half = np.array([
        (2 + np.sqrt(2)) / 4,
        -np.sqrt(2) / 4,
        (2 - np.sqrt(2)) / 4,
        np.sqrt(2) / 4,
    ])
    assert np.allclose(B4_half, expected_B4_half), (B4_half, expected_B4_half)
    assert np.allclose(cconv(B4_half, B4_half), B4)
    assert np.isclose(np.linalg.norm(B4_half), 1.0)
    # Check similarity <B^0, B^x> = (1 + cos(pi/2 * x))/2
    for x in [-1.0, 0.0, 0.5, 1.0, 2.0]:
        bx = bind_power(B4, x)
        assert np.isclose(bx[0], 0.5 * (1.0 + np.cos(0.5 * np.pi * x)))
    print("d=4 B=(1/2,-1/2,1/2,1/2): F(B)=[1, i, 1, -i], B^(1/2) =", B4_half, "OK")

    # 3. d=4 unitary but NOT positive-unitary: q = (0, 1, 0, 0)
    q4 = np.array([0.0, 1.0, 0.0, 0.0])
    Fq4 = np.fft.fft(q4)
    assert np.allclose(Fq4, [1.0, -1j, -1.0, 1j]), Fq4
    q4_half_complex = np.fft.ifft(Fq4 ** 0.5)
    assert np.max(np.abs(np.imag(q4_half_complex))) > 0.2
    print("d=4 q=(0,1,0,0): F(q)=[1, -i, -1, i], Nyquist=-1 -> q^(1/2) complex:", q4_half_complex)

    # 4. d=4 unit-length but NOT unitary: v = (1, 1, 0, 0) / sqrt(2)
    v4 = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0)
    Fv4 = np.fft.fft(v4)
    assert np.allclose(np.abs(Fv4), [np.sqrt(2), 1.0, 0.0, 1.0])
    for k in [1, 2, 4, 6, 10]:
        vk = bind_power_int(v4, k)
        expected_norm2 = (2**k + 2) / 4.0
        assert np.isclose(np.dot(vk, vk), expected_norm2)
    print("d=4 non-unitary v=(1,1,0,0)/sqrt(2): ||v^k||^2 = (2^k + 2)/4 verified OK")


def make_norm_growth_and_int_heatmap():
    rng = np.random.default_rng(SEED)
    d = 256
    B_rand = random_unit_vector(d, rng)
    B_unit = random_unitary_vector(d, rng, positive=True)

    ks = np.arange(0, 31)
    norms_rand = []
    norms_unit = []
    F_rand = np.fft.fft(B_rand)
    F_unit = np.fft.fft(B_unit)
    for k in ks:
        vr = np.real(np.fft.ifft(F_rand ** k))
        vu = np.real(np.fft.ifft(F_unit ** k))
        norms_rand.append(np.linalg.norm(vr))
        norms_unit.append(np.linalg.norm(vu))
    save_dat("norm_growth.dat", "k rand_norm unit_norm", [ks, norms_rand, norms_unit])
    print(f"Norm growth (d=256): max|F(B_rand)|={np.max(np.abs(F_rand)):.3f}, "
          f"||B_rand^10||={norms_rand[10]:.2f}, ||B_rand^20||={norms_rand[20]:.2f}, "
          f"||B_unit^30||={norms_unit[30]:.6f}")

    # Pairwise dot product heatmap for k = 0..10 (unitary B, d=256)
    ks10 = np.arange(0, 11)
    vecs = np.array([bind_power_int(B_unit, int(k)) for k in ks10])
    sim_mat = vecs @ vecs.T
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=220)
    im = ax.imshow(sim_mat, cmap="RdBu_r", vmin=-0.3, vmax=1.0, origin="lower")
    ax.set_xticks(ks10)
    ax.set_yticks(ks10)
    ax.set_xlabel("$k_2$")
    ax.set_ylabel("$k_1$")
    ax.set_title(r"$\langle B^{k_1}, B^{k_2}\rangle$ (unitary $B$, $d=256$)", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "int_powers_heatmap.png"), dpi=220)
    plt.close(fig)


def make_sinc_and_dim_curves():
    rng = np.random.default_rng(SEED)
    xs = np.linspace(-5.0, 5.0, 401)
    ideal_sinc = np.sinc(xs)  # numpy sinc(x) = sin(pi x)/(pi x)

    # 1. <B^0, B^x> for d = 64, 256, 1024
    cols = [xs, ideal_sinc]
    names = ["x", "sinc"]
    for d in [64, 256, 1024]:
        B = random_unitary_vector(d, rng, positive=True)
        B0 = bind_power(B, 0.0)
        sims = np.array([np.dot(B0, bind_power(B, x)) for x in xs])
        rmse = np.sqrt(np.mean((sims - ideal_sinc) ** 2))
        print(f"1D sinc RMSE (d={d}): {rmse:.4f}")
        cols.append(sims)
        names.append(f"d{d}")
    save_dat("sinc_dims.dat", " ".join(names), cols)

    # 2. Shifted peak <S(0.3), S(q)> for d=512 (PN6 §3a) and <S(1.5), S(q)> with h=1 vs h=2 (Test 6)
    X512 = random_unitary_vector(512, rng, positive=True)
    S_03 = bind_power(X512, 0.3)
    sims_03 = np.array([np.dot(S_03, bind_power(X512, q)) for q in xs])
    ideal_03 = np.sinc(xs - 0.3)
    save_dat("sinc_shifted.dat", "q sim ideal", [xs, sims_03, ideal_03])

    # Length-scale comparison centered at x0 = 1.5, h=1 vs h=2
    S_15_h1 = bind_power(X512, 1.5 / 1.0)
    S_15_h2 = bind_power(X512, 1.5 / 2.0)
    sim_h1 = np.array([np.dot(S_15_h1, bind_power(X512, q / 1.0)) for q in xs])
    sim_h2 = np.array([np.dot(S_15_h2, bind_power(X512, q / 2.0)) for q in xs])
    save_dat(
        "sinc_lengthscale.dat",
        "q ideal_h1 ideal_h2 sim_h1 sim_h2",
        [xs, np.sinc((xs - 1.5) / 1.0), np.sinc((xs - 1.5) / 2.0), sim_h1, sim_h2],
    )


def make_2d_and_scene_and_capacity():
    rng = np.random.default_rng(SEED)
    d = 512
    X = random_unitary_vector(d, rng, positive=True)
    Y = random_unitary_vector(d, rng, positive=True)

    xs = np.linspace(-5.0, 5.0, 101)
    ys = np.linspace(-5.0, 5.0, 101)
    grid_ssps = make_grid_ssps(X, Y, xs, ys)

    # 2D encode S(2, -1) and shift S(1, 2) (*) S(0.5, -0.7) = S(1.5, 1.3)
    S_2m1 = encode_2d(X, Y, 2.0, -1.0)
    dx, dy, pk, sim_2m1 = decode_grid(S_2m1, grid_ssps, xs, ys)
    print(f"2D decode S(2,-1): ({dx:.2f}, {dy:.2f}), peak={pk:.4f}")

    S1 = encode_2d(X, Y, 1.0, 2.0)
    S2 = encode_2d(X, Y, 0.5, -0.7)
    S_shift = cconv(S1, S2)
    sx, sy, spk, sim_shift = decode_grid(S_shift, grid_ssps, xs, ys)
    print(f"2D shift decode S(1,2)(*)S(0.5,-0.7): ({sx:.2f}, {sy:.2f}), peak={spk:.4f}")

    # Plot 2D single-position & shifted-position heatmaps side by side
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=220)
    for ax, sim, title, true_pt in [
        (axes[0], sim_2m1, r"$\langle S(2,-1),\, S(x,y)\rangle$", (2.0, -1.0)),
        (axes[1], sim_shift, r"$\langle S(1,2)\circledast S(0.5,-0.7),\, S(x,y)\rangle$", (1.5, 1.3)),
    ]:
        im = ax.imshow(sim, extent=[-5, 5, -5, 5], origin="lower", cmap="viridis", vmin=-0.25, vmax=1.0)
        ax.plot(true_pt[0], true_pt[1], "r+", ms=9, mew=1.8)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_title(title, fontsize=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "ssp_2d_and_shift.png"), dpi=220)
    plt.close(fig)

    # Multi-object scene: CAT (2, 1), DOG (-1, -2), BIRD (0, 3)
    CAT = random_unit_vector(d, rng)
    DOG = random_unit_vector(d, rng)
    BIRD = random_unit_vector(d, rng)
    M_raw = (
        cconv(CAT, encode_2d(X, Y, 2.0, 1.0))
        + cconv(DOG, encode_2d(X, Y, -1.0, -2.0))
        + cconv(BIRD, encode_2d(X, Y, 0.0, 3.0))
    )
    M = M_raw / np.linalg.norm(M_raw)

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), dpi=220)
    for ax, name, vec, pt in [
        (axes[0], "CAT", CAT, (2.0, 1.0)),
        (axes[1], "DOG", DOG, (-1.0, -2.0)),
        (axes[2], "BIRD", BIRD, (0.0, 3.0)),
    ]:
        q = cconv(M, involution(vec))
        qx, qy, qpk, qsim = decode_grid(q, grid_ssps, xs, ys)
        print(f"Scene query {name}: decoded=({qx:.2f}, {qy:.2f}), peak={qpk:.3f}")
        im = ax.imshow(qsim, extent=[-5, 5, -5, 5], origin="lower", cmap="viridis", vmin=-0.2, vmax=0.75)
        ax.plot(pt[0], pt[1], "r+", ms=9, mew=1.8)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_title(f"Query {name}: ({qx:.1f}, {qy:.1f}), peak={qpk:.2f}", fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "scene_queries.png"), dpi=220)
    plt.close(fig)

    # Whole-scene shift by (-1, 1) -> CAT (1,2), DOG (-2,-1), BIRD (-1,4)
    M_shifted = cconv(M, encode_2d(X, Y, -1.0, 1.0))
    for name, vec in [("CAT", CAT), ("DOG", DOG), ("BIRD", BIRD)]:
        q = cconv(M_shifted, involution(vec))
        qx, qy, qpk, _ = decode_grid(q, grid_ssps, xs, ys)
        print(f"Shifted scene query {name}: decoded=({qx:.2f}, {qy:.2f}), peak={qpk:.3f}")

    # Capacity sweep: K = 2, 5, 10, 20, 30, 50 at d = 512 (and d = 128)
    Ks = [2, 5, 10, 20, 30, 50]
    n_trials = 8
    xs_c = np.linspace(-4.0, 4.0, 81)
    ys_c = np.linspace(-4.0, 4.0, 81)

    results = {}
    for d_cap in [128, 512]:
        Xc = random_unitary_vector(d_cap, rng, positive=True)
        Yc = random_unitary_vector(d_cap, rng, positive=True)
        gss = make_grid_ssps(Xc, Yc, xs_c, ys_c)
        mean_err = []
        frac_ok = []
        mean_pk = []
        for K in Ks:
            errs = []
            pks = []
            for _ in range(n_trials):
                objs = [random_unit_vector(d_cap, rng) for _ in range(K)]
                pts = rng.uniform(-3.5, 3.5, size=(K, 2))
                scene = sum(cconv(objs[i], encode_2d(Xc, Yc, pts[i, 0], pts[i, 1])) for i in range(K))
                scene = scene / np.linalg.norm(scene)
                for i in range(min(K, 10)):
                    q = cconv(scene, involution(objs[i]))
                    dx, dy, pk, _ = decode_grid(q, gss, xs_c, ys_c)
                    err = np.hypot(dx - pts[i, 0], dy - pts[i, 1])
                    errs.append(err)
                    pks.append(pk)
            mean_err.append(float(np.mean(errs)))
            frac_ok.append(float(np.mean(np.array(errs) < 0.35)))
            mean_pk.append(float(np.mean(pks)))
        results[d_cap] = (mean_err, frac_ok, mean_pk)
        print(f"Capacity d={d_cap}:")
        for K, e, f, p in zip(Ks, mean_err, frac_ok, mean_pk):
            print(f"  K={K:2d}: mean_err={e:.3f}, acc(<0.35)={f:.2f}, peak={p:.3f}")

    save_dat(
        "scene_capacity.dat",
        "K err128 acc128 pk128 err512 acc512 pk512 theory_pk",
        [
            Ks,
            results[128][0], results[128][1], results[128][2],
            results[512][0], results[512][1], results[512][2],
            [1.0 / np.sqrt(K) for K in Ks],
        ],
    )


def make_nengo_and_place_cells():
    rng = np.random.default_rng(SEED)
    d = 128
    X = random_unitary_vector(d, rng, positive=True)
    Y = random_unitary_vector(d, rng, positive=True)

    xs = np.linspace(-4.0, 4.0, 81)
    ys = np.linspace(-4.0, 4.0, 81)
    grid_ssps = make_grid_ssps(X, Y, xs, ys)

    # 1. Neuron sweep representing S(2, -1) in a single d-D ensemble
    target = encode_2d(X, Y, 2.0, -1.0)
    npds = [3, 5, 10, 25, 50]
    errs, peaks, norms = [], [], []
    for npd in npds:
        with nengo.Network(seed=SEED) as model:
            stim = nengo.Node(target)
            state = nengo.Ensemble(n_neurons=d * npd, dimensions=d, radius=1.0)
            nengo.Connection(stim, state, synapse=None)
            p_state = nengo.Probe(state, synapse=0.03)
        with nengo.Simulator(model, progress_bar=False) as sim:
            sim.run(0.3)
        s_hat = sim.data[p_state][150:].mean(axis=0)
        dx, dy, pk, _ = decode_grid(s_hat, grid_ssps, xs, ys)
        err = float(np.hypot(dx - 2.0, dy - (-1.0)))
        nrm = float(np.linalg.norm(s_hat))
        errs.append(err)
        peaks.append(pk)
        norms.append(nrm)
        print(f"Nengo represent npd={npd:2d} (N={d*npd:4d}): decoded=({dx:.2f},{dy:.2f}), "
              f"err={err:.3f}, peak={pk:.3f}, ||S_hat||={nrm:.3f}")

    save_dat("nengo_sweep.dat", "npd N err peak norm", [npds, [d * k for k in npds], errs, peaks, norms])

    # 2. Neural shift: S(1, 2) (*) S(0.5, -0.7) -> S(1.5, 1.3)
    s1 = encode_2d(X, Y, 1.0, 2.0)
    s2 = encode_2d(X, Y, 0.5, -0.7)
    with nengo.Network(seed=SEED) as model:
        in1 = nengo.Node(s1)
        in2 = nengo.Node(s2)
        state = nengo.Ensemble(n_neurons=d * 20, dimensions=d, radius=1.0)
        shifted = nengo.Ensemble(n_neurons=d * 20, dimensions=d, radius=1.0)
        cconv_net = nengo.networks.CircularConvolution(n_neurons=100, dimensions=d)
        nengo.Connection(in1, state, synapse=None)
        nengo.Connection(state, cconv_net.input_a, synapse=0.01)
        nengo.Connection(in2, cconv_net.input_b, synapse=None)
        nengo.Connection(cconv_net.output, shifted, synapse=0.01)
        p_st = nengo.Probe(state, synapse=0.03)
        p_sh = nengo.Probe(shifted, synapse=0.03)
    with nengo.Simulator(model, progress_bar=False) as sim:
        sim.run(0.35)
    st_hat = sim.data[p_st][180:].mean(axis=0)
    sh_hat = sim.data[p_sh][180:].mean(axis=0)
    x1, y1, pk1, _ = decode_grid(st_hat, grid_ssps, xs, ys)
    x2, y2, pk2, _ = decode_grid(sh_hat, grid_ssps, xs, ys)
    print(f"Neural shift: state=({x1:.2f},{y1:.2f}) pk={pk1:.3f}, shifted=({x2:.2f},{y2:.2f}) pk={pk2:.3f}")

    # 3. Place cells (SSP encoders + raised intercepts) vs default random encoders
    pref_pts = np.array([[-2.0, -1.5], [1.8, -1.2], [0.0, 2.0]])
    ssp_encoders = np.array([encode_2d(X, Y, px, py) for px, py in pref_pts])
    rand_encoders = np.array([random_unit_vector(d, rng) for _ in range(3)])

    flat_inputs = grid_ssps.reshape(-1, d)

    with nengo.Network(seed=SEED) as model:
        ens_place = nengo.Ensemble(
            n_neurons=3,
            dimensions=d,
            encoders=ssp_encoders,
            intercepts=np.array([0.35, 0.35, 0.35]),
            max_rates=np.array([150.0, 150.0, 150.0]),
        )
        ens_rand = nengo.Ensemble(
            n_neurons=3,
            dimensions=d,
            encoders=rand_encoders,
            intercepts=np.array([-0.1, -0.1, -0.1]),
            max_rates=np.array([150.0, 150.0, 150.0]),
        )
    with nengo.Simulator(model, progress_bar=False) as sim:
        _, A_place = tuning_curves(ens_place, sim, inputs=flat_inputs)
        _, A_rand = tuning_curves(ens_rand, sim, inputs=flat_inputs)

    A_place = A_place.reshape(len(ys), len(xs), 3)
    A_rand = A_rand.reshape(len(ys), len(xs), 3)

    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.2), dpi=220)
    for j in range(3):
        im1 = axes[0, j].imshow(A_place[:, :, j], extent=[-4, 4, -4, 4], origin="lower", cmap="inferno", vmin=0, vmax=150)
        axes[0, j].plot(pref_pts[j, 0], pref_pts[j, 1], "c+", ms=8, mew=1.6)
        axes[0, j].set_title(f"SSP encoder at ({pref_pts[j,0]:.1f}, {pref_pts[j,1]:.1f})", fontsize=9)
        axes[0, j].set_ylabel("$y$" if j == 0 else "")
        fig.colorbar(im1, ax=axes[0, j], fraction=0.046, pad=0.04)

        im2 = axes[1, j].imshow(A_rand[:, :, j], extent=[-4, 4, -4, 4], origin="lower", cmap="inferno", vmin=0, vmax=150)
        axes[1, j].set_title(f"Random encoder #{j+1} (int=-0.1)", fontsize=9)
        axes[1, j].set_xlabel("$x$")
        axes[1, j].set_ylabel("$y$" if j == 0 else "")
        fig.colorbar(im2, ax=axes[1, j], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "place_vs_random_encoders.png"), dpi=220)
    plt.close(fig)


def make_hex_ssp_plot():
    """Generate 3 panels: single 3-wave HexSSP (grid cell), 6 rotated copies, and rotated+scaled."""
    xs = np.linspace(-4.0, 4.0, 121)
    ys = np.linspace(-4.0, 4.0, 121)
    XX, YY = np.meshgrid(xs, ys)

    # Base equilateral triangle wave vectors (angles 0, 120, 240 deg)
    base_angles = np.deg2rad([0.0, 120.0, 240.0])
    k_base = np.pi * np.column_stack([np.cos(base_angles), np.sin(base_angles)])  # (3, 2)

    def similarity_from_A(A):
        # S(0,0) . S(x,y) = (1 + 2 * sum_j cos(k_j . [x,y])) / (1 + 2*m)
        dots = XX[..., None] * A[:, 0] + YY[..., None] * A[:, 1]  # (ny, nx, m)
        m = A.shape[0]
        return (1.0 + 2.0 * np.sum(np.cos(dots), axis=-1)) / (1.0 + 2.0 * m)

    # Panel 1: single 3-vector simplex (pure hexagonal grid)
    A1 = k_base

    # Panel 2: 6 rotations of the simplex
    rots = np.linspace(0.0, np.pi / 3.0, 6, endpoint=False)
    A2_list = []
    for th in rots:
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A2_list.append(k_base @ R.T)
    A2 = np.vstack(A2_list)

    # Panel 3: 6 rotations x 5 scales
    scales = np.linspace(0.4, 1.4, 5)
    A3_list = []
    for s in scales:
        for th in rots:
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            A3_list.append(s * (k_base @ R.T))
    A3 = np.vstack(A3_list)

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), dpi=220)
    for ax, A, title in [
        (axes[0], A1, "1 simplex (3 waves): grid cell"),
        (axes[1], A2, "6 rotations: central peak + rings"),
        (axes[2], A3, "6 rotations $\\times$ 5 scales: smooth peak"),
    ]:
        sim = similarity_from_A(A)
        im = ax.imshow(sim, extent=[-4, 4, -4, 4], origin="lower", cmap="viridis", vmin=-0.35, vmax=1.0)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_title(title, fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "hex_ssp_kernels.png"), dpi=220)
    plt.close(fig)


def make_probability_fie_data():
    """1D Gaussian mixture estimated with SSP FIE and Glad (2003) ReLU correction."""
    rng = np.random.default_rng(SEED)
    d = 512
    h = 0.8
    X = random_unitary_vector(d, rng, positive=True)

    # Mixture of two Gaussians: 0.6 N(-1.5, 0.5^2) + 0.4 N(1.5, 0.6^2)
    n = 400
    n1 = int(0.6 * n)
    n2 = n - n1
    samples = np.concatenate([
        rng.normal(-1.5, 0.5, size=n1),
        rng.normal(1.5, 0.6, size=n2),
    ])

    # Build M_{X,n} = (1 / (n h)) sum X^{x_i / h}
    px = np.angle(np.fft.rfft(X))
    M = np.mean(np.fft.irfft(np.exp(1j * (samples[:, None] / h) * px[None, :]), n=d, axis=-1), axis=0) / h

    xs = np.linspace(-5.0, 5.0, 301)
    dx = xs[1] - xs[0]
    phi_grid = np.fft.irfft(np.exp(1j * (xs[:, None] / h) * px[None, :]), n=d, axis=-1)
    f_fie = phi_grid @ M

    # Find xi so integral max(0, f_fie - xi) dx = 1 via bisection
    lo, hi = -1.0, float(np.max(f_fie))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        area = float(np.trapezoid(np.maximum(0.0, f_fie - mid), xs))
        if area > 1.0:
            lo = mid
        else:
            hi = mid
    xi = 0.5 * (lo + hi)
    f_corr = np.maximum(0.0, f_fie - xi)

    f_true = (
        0.6 / (0.5 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xs + 1.5) / 0.5) ** 2)
        + 0.4 / (0.6 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xs - 1.5) / 0.6) ** 2)
    )
    print(f"FIE probability demo (d={d}, n={n}, h={h}): min(f_fie)={np.min(f_fie):.4f}, "
          f"xi={xi:.4f}, area(f_corr)={np.trapezoid(f_corr, xs):.4f}")

    save_dat("prob_fie.dat", "x true fie corr", [xs, f_true, f_fie, f_corr])


if __name__ == "__main__":
    check_hand_algebra()
    make_norm_growth_and_int_heatmap()
    make_sinc_and_dim_curves()
    make_2d_and_scene_and_capacity()
    make_nengo_and_place_cells()
    make_hex_ssp_plot()
    make_probability_fie_data()
    print("\nALL PN6 DATA & FIGURES GENERATED SUCCESSFULLY.")
