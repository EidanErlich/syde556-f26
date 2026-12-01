"""Verification and plot data generation for:
  - 556_PN5_theory_guide.tex
  - 556_PN5_practice_test_B.tex
  - 556_PN5_practice_test_B_solutions.tex

Run from practice_notebooks/pn5_data:
    ../../.venv/bin/python make_data_testB.py
"""

import warnings
import numpy as np

warnings.filterwarnings("ignore")

SEED = 556


def save(name, header, cols):
    data = np.column_stack(cols)
    np.savetxt(name, data, header=header, comments="", fmt="%.6g")


def cconv_def(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a.size
    z = np.zeros(d)
    for i in range(d):
        for j in range(d):
            z[i] += a[j] * b[(i - j) % d]
    return z


def cconv_fft(a, b):
    return np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)))


def involution(a):
    a = np.asarray(a, dtype=float)
    out = np.empty_like(a)
    out[0] = a[0]
    out[1:] = a[1:][::-1]
    return out


def verify_all_math():
    # --- Q1(a): x = (1, 1, 0, 0), y = (1, 0, 1, 0) ---
    x = np.array([1.0, 1.0, 0.0, 0.0])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    xy = cconv_def(x, y)
    assert np.allclose(xy, cconv_fft(x, y))
    assert np.allclose(xy, [1.0, 1.0, 1.0, 1.0]), xy

    x_inv = involution(x)
    assert np.allclose(x_inv, [1.0, 0.0, 0.0, 1.0]), x_inv

    rec = cconv_def(xy, x_inv)
    assert np.allclose(rec, [2.0, 2.0, 2.0, 2.0]), rec

    # Norm check for x
    assert np.isclose(np.linalg.norm(y), np.sqrt(2.0))
    assert np.isclose(np.linalg.norm(xy), 2.0)

    # Normalized x_hat is STILL not unitary!
    x_hat = x / np.linalg.norm(x)
    w = np.array([1.0, -1.0, 1.0, -1.0])
    xh_w = cconv_def(x_hat, w)
    assert np.allclose(xh_w, [0.0, 0.0, 0.0, 0.0]), xh_w
    fft_x_hat = np.fft.fft(x_hat)
    assert np.allclose(np.abs(fft_x_hat), [np.sqrt(2), 1.0, 0.0, 1.0])

    # --- Theory guide worked example: a = (1, 2, 0, -1), b = (0, 1, 0, 0) and (2, 1, -1, 0) ---
    q_shift = np.array([0.0, 1.0, 0.0, 0.0])
    v_ex = np.array([2.0, 3.0, -1.0, 4.0])
    assert np.allclose(cconv_def(v_ex, q_shift), [4.0, 2.0, 3.0, -1.0])
    assert np.allclose(cconv_def(cconv_def(v_ex, q_shift), involution(q_shift)), v_ex)
    assert np.allclose(np.abs(np.fft.fft(q_shift)), [1.0, 1.0, 1.0, 1.0])

    # --- Q2(a): Noisy copy ---
    # d = 100, sigma = 0.2 -> d*sigma^2 = 100 * 0.04 = 4
    sim_100 = 1.0 / np.sqrt(1.0 + 100 * 0.2**2)
    sd_100 = 1.0 / np.sqrt(100)
    assert np.isclose(sim_100, 1.0 / np.sqrt(5.0))
    assert np.isclose(sd_100, 0.1)
    snr_100 = sim_100 / sd_100  # 10 / sqrt(5) = 2*sqrt(5) ~ 4.4721
    assert np.isclose(snr_100, 2.0 * np.sqrt(5.0))

    # d = 400, sigma = 0.2 -> d*sigma^2 = 400 * 0.04 = 16
    sim_400 = 1.0 / np.sqrt(1.0 + 400 * 0.2**2)
    sd_400 = 1.0 / np.sqrt(400)
    assert np.isclose(sim_400, 1.0 / np.sqrt(17.0))
    assert np.isclose(sd_400, 0.05)
    snr_400 = sim_400 / sd_400  # 20 / sqrt(17) ~ 4.8507 -> approaches 1/sigma = 5
    assert np.isclose(snr_400, 20.0 / np.sqrt(17.0))

    print(f"Q2(a): d=100: sim=1/sqrt(5)={sim_100:.4f}, sd={sd_100:.4f}, ratio={snr_100:.4f}")
    print(f"Q2(a): d=400: sim=1/sqrt(17)={sim_400:.4f}, sd={sd_400:.4f}, ratio={snr_400:.4f}, limit=1/sigma={1/0.2:.4f}")

    # --- Q2(b): Cleanup capacity scaling ---
    # M = 5 at d = 64 -> sqrt((5-1)/64) = sqrt(4/64) = 2/8 = 0.25
    # M = 17 -> (M-1)/d = 16/d = 4/64 = 1/16 -> d = 256!
    assert np.isclose(np.sqrt((5 - 1) / 64.0), 0.25)
    assert np.isclose(np.sqrt((17 - 1) / 256.0), 0.25)
    print("Q2(b): M=5, d=64 -> SD=0.25; M=17 -> d=256 gives same SD=0.25")

    # --- Q3(b): Raven's matrix numerical check with high-d unitary vectors ---
    rng = np.random.default_rng(SEED)
    d = 1024

    def rand_unitary(rng, d):
        # Random phases with Hermitian symmetry so IFFT is real and |FFT|=1
        phases = np.zeros(d)
        phases[0] = 0.0
        half = d // 2
        if d % 2 == 0:
            phases[half] = 0.0
            r = rng.uniform(-np.pi, np.pi, size=half - 1)
            phases[1:half] = r
            phases[half + 1:] = -r[::-1]
        else:
            r = rng.uniform(-np.pi, np.pi, size=half)
            phases[1:half + 1] = r
            phases[half + 1:] = -r[::-1]
        return np.real(np.fft.ifft(np.exp(1j * phases)))

    ONE = rand_unitary(rng, d)
    TWO = cconv_fft(ONE, ONE)
    SQ = rand_unitary(rng, d)
    TR = rand_unitary(rng, d)
    C1 = cconv_fft(ONE, SQ)
    C2 = cconv_fft(ONE, SQ) + cconv_fft(ONE, TR)
    C3 = cconv_fft(TWO, SQ)
    T = cconv_fft(C2, involution(C1))
    C4 = cconv_fft(C3, T)
    target = cconv_fft(TWO, SQ) + cconv_fft(TWO, TR)
    # Check cosine similarity between C4 and target
    cos_sim = np.dot(C4, target) / (np.linalg.norm(C4) * np.linalg.norm(target))
    assert cos_sim > 0.99, cos_sim
    print(f"Q3(b): Raven's C4 cosine similarity to TWO*SQ + TWO*TR = {cos_sim:.6f}")

    # --- Q4: Exact ODEs ---
    # tau = 0.1, B' = 0.2 -> B = 2.0 s^-1
    # CAT on [0, 0.4), DOG on [0.4, 0.8), 0 on [0.8, 2.0]
    tau = 0.1
    Bp = 0.2
    B = Bp / tau
    assert np.isclose(B, 2.0)

    def exact_step(x0, u, A, B, h):
        if abs(A) < 1e-12:
            return x0 + B * u * h
        eh = np.exp(A * h)
        return eh * x0 + (B * u / A) * (eh - 1.0)

    t = np.linspace(0.0, 2.0, 201)
    cols = [t]
    header = ["t"]
    for Ap, tag in ((1.0, "a10"), (0.6, "a06"), (1.1, "a11")):
        A = (Ap - 1.0) / tau
        bounds = [0.0, 0.4, 0.8, 2.0]
        drives = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
        sc = [0.0]
        sd = [0.0]
        for (uc, ud), t0, t1 in zip(drives, bounds[:-1], bounds[1:]):
            sc.append(exact_step(sc[-1], uc, A, B, t1 - t0))
            sd.append(exact_step(sd[-1], ud, A, B, t1 - t0))
        cs = np.empty_like(t)
        ds = np.empty_like(t)
        for i, ti in enumerate(t):
            if ti < 0.4:
                k, t0, uc, ud = 0, 0.0, 1.0, 0.0
            elif ti < 0.8:
                k, t0, uc, ud = 1, 0.4, 0.0, 1.0
            else:
                k, t0, uc, ud = 2, 0.8, 0.0, 0.0
            cs[i] = exact_step(sc[k], uc, A, B, ti - t0)
            ds[i] = exact_step(sd[k], ud, A, B, ti - t0)
        cols.extend([cs, ds])
        header.extend([f"cat_{tag}", f"dog_{tag}"])
        print(f"Q4 A'={Ap:.1f} (A={A:+.1f}, B={B:.1f}):")
        print(f"   t=0.4: CAT={sc[1]:.6f}, DOG={sd[1]:.6f}")
        print(f"   t=0.8: CAT={sc[2]:.6f}, DOG={sd[2]:.6f}")
        print(f"   t=2.0: CAT={sc[3]:.6f}, DOG={sd[3]:.6f}")

    # Exact closed-form assertions for Q4
    # A'=1.0: A=0, B=2 -> t=0.4: CAT=0.8, DOG=0; t=0.8: CAT=0.8, DOG=0.8; t=2.0: 0.8, 0.8
    # A'=0.6: A=-4, B=2 -> steady state = 2/4 = 0.5
    #   t=0.4: CAT = 0.5*(1 - exp(-1.6))
    #   t=0.8: CAT = 0.5*(1 - exp(-1.6))*exp(-1.6), DOG = 0.5*(1 - exp(-1.6))
    cat_06_04 = 0.5 * (1.0 - np.exp(-1.6))
    cat_06_08 = cat_06_04 * np.exp(-1.6)
    dog_06_08 = cat_06_04
    assert np.isclose(cat_06_04, 0.39905174, atol=1e-6)
    assert np.isclose(cat_06_08, 0.08056716, atol=1e-6)
    assert np.isclose(dog_06_08, 0.39905174, atol=1e-6)

    # A'=1.1: A=+1, B=2
    #   t=0.4: CAT = 2*(exp(0.4) - 1)
    #   t=0.8: CAT = 2*(exp(0.4) - 1)*exp(0.4) = 2*(exp(0.8) - exp(0.4))
    #   t=0.8: DOG = 2*(exp(0.4) - 1)
    cat_11_04 = 2.0 * (np.exp(0.4) - 1.0)
    cat_11_08 = 2.0 * (np.exp(0.8) - np.exp(0.4))
    dog_11_08 = 2.0 * (np.exp(0.4) - 1.0)
    assert np.isclose(cat_11_04, 0.9836494, atol=1e-6)
    assert np.isclose(cat_11_08, 1.4674325, atol=1e-6)
    assert np.isclose(dog_11_08, 0.9836494, atol=1e-6)
    print(f"Q4 exact checks: A'=0.6 at t=0.8: CAT={cat_06_08:.4f}, DOG={dog_06_08:.4f}")
    print(f"Q4 exact checks: A'=1.1 at t=0.8: CAT={cat_11_08:.4f}, DOG={dog_11_08:.4f}")

    save("testB_memory_ode.dat", " ".join(header), cols)
    print("Saved testB_memory_ode.dat")


def generate_testB_bg():
    import nengo

    def utilities(t):
        if t < 0.5:
            return [0.4, 0.5, 0.85, 0.3]
        return [0.75, 0.4, 0.3, 0.2]

    model = nengo.Network(seed=SEED)
    with model:
        u = nengo.Node(utilities)
        bg = nengo.networks.BasalGanglia(dimensions=4, n_neurons_per_ensemble=80)
        thal = nengo.networks.Thalamus(dimensions=4, n_neurons_per_ensemble=50)
        nengo.Connection(u, bg.input, synapse=None)
        nengo.Connection(bg.output, thal.input, synapse=0.008)
        p_bg = nengo.Probe(bg.output, synapse=0.01)
        p_th = nengo.Probe(thal.output, synapse=0.01)

    with nengo.Simulator(model, dt=0.001, progress_bar=False) as sim:
        sim.run(1.0)

    t = sim.trange()[::10]
    bg_o = sim.data[p_bg][::10]
    th_o = sim.data[p_th][::10]
    save(
        "testB_bg.dat",
        "t gpi0 gpi1 gpi2 gpi3 th0 th1 th2 th3",
        [t, bg_o[:, 0], bg_o[:, 1], bg_o[:, 2], bg_o[:, 3],
         th_o[:, 0], th_o[:, 1], th_o[:, 2], th_o[:, 3]],
    )
    for mark in (0.35, 0.85):
        i = int(np.argmin(np.abs(t - mark)))
        print(f"Q5(b) BG t={mark:.2f}: GPi={np.array2string(bg_o[i], precision=2)}  "
              f"Thal={np.array2string(th_o[i], precision=2)}")
    print("Saved testB_bg.dat")


if __name__ == "__main__":
    verify_all_math()
    generate_testB_bg()
    print("ALL VERIFICATIONS PASSED.")
