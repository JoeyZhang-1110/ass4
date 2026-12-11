"""Genetic Algorithm written from scratch (numpy only).

Chromosome (11 genes): 10 bits encoding the batch size + 1 categorical gene for the activation.
  bits b9..b0 -> v in [0, 1023] -> B = round(16 * 2 ** (6 v / 1023))  (log scale; every bit string is valid,
  all-zeros -> 16, all-ones -> 1024, monotone in v)
  gene 10     -> activation index in {0: relu, 1: sigmoid, 2: tanh}  (an integer gene, so no invalid 2-bit code 11)
Parent selection : roulette wheel (fitness-proportional), optional windowing f - min(f) + eps.
Crossover        : one-point, cut c ~ U{1..10}; child1 = p1[:c] + p2[c:], child2 = p2[:c] + p1[c:].
Mutation         : independent bit flips (p_bit), activation gene re-drawn from the *other* two with p_act.
Survivor selection (age based): every individual ages by 1 per generation; each generation the n_off oldest
  individuals are removed (ties: random) and replaced by the n_off children, so each individual lives N / n_off
  generations regardless of its fitness.
"""
import numpy as np

N_BITS = 10
ACTS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024


def decode(ch):
    v = int("".join(str(int(b)) for b in ch[:N_BITS]), 2)
    B = int(round(B_MIN * 2 ** (6 * v / (2 ** N_BITS - 1))))
    return min(max(B, B_MIN), B_MAX), ACTS[int(ch[N_BITS])]


def encode(B, act):
    v = int(round(np.log2(B / B_MIN) / 6 * (2 ** N_BITS - 1)))
    v = min(max(v, 0), 2 ** N_BITS - 1)
    bits = [int(c) for c in format(v, f"0{N_BITS}b")]
    return np.array(bits + [ACTS.index(act)], dtype=np.int64)


def roulette(fit, k, rng, window=True, eps=1e-3):
    """Draw k parent indices with P(i) proportional to fitness.
    Edge cases: negative / NaN fitness -> 0; all-equal fitness -> uniform; window subtracts min so that
    F1 scores like 0.93 vs 0.95 still create selection pressure."""
    f = np.nan_to_num(np.asarray(fit, dtype=float), nan=0.0)
    f = np.clip(f, 0, None)
    if window:
        f = f - f.min() + eps
    s = f.sum()
    p = np.full(len(f), 1.0 / len(f)) if s <= 0 or not np.isfinite(s) else f / s
    # explicit wheel: cumulative sum + uniform spins (np.searchsorted), not rng.choice, so the rule is visible
    cum = np.cumsum(p); cum[-1] = 1.0
    return np.searchsorted(cum, rng.random(k), side="right")


def one_point_crossover(p1, p2, rng, cut=None):
    L = len(p1)
    c = int(rng.integers(1, L)) if cut is None else cut   # cut in 1..L-1 -> both children always take genes from both
    return np.concatenate([p1[:c], p2[c:]]), np.concatenate([p2[:c], p1[c:]]), c


def mutate(ch, rng, p_bit, p_act):
    ch = ch.copy()
    flip = rng.random(N_BITS) < p_bit
    ch[:N_BITS] = np.where(flip, 1 - ch[:N_BITS], ch[:N_BITS])
    if rng.random() < p_act:
        ch[N_BITS] = rng.choice([a for a in range(len(ACTS)) if a != ch[N_BITS]])
    return ch


def run_ga(fitness_fn, pop_size=10, n_gen=10, n_off=4, p_cross=0.9, p_bit=0.1, p_act=0.15, seed=0,
           window=True, init=None, log=print):
    """fitness_fn(B, act) -> float. Returns a history dict with every individual of every generation."""
    rng = np.random.default_rng(seed)
    assert 0 < n_off <= pop_size and n_off % 2 == 0, "n_off must be even and <= pop_size"
    if init is None:
        pop = [np.concatenate([rng.integers(0, 2, N_BITS), [rng.integers(0, 3)]]) for _ in range(pop_size)]
    else:
        pop = [np.array(c) for c in init]
    ids = list(range(pop_size)); next_id = pop_size
    age = [0] * pop_size
    parents = [(-1, -1)] * pop_size
    born = [0] * pop_size
    fit = [fitness_fn(*decode(c)) for c in pop]
    n_evals = pop_size
    hist = {"gens": [], "params": dict(pop_size=pop_size, n_gen=n_gen, n_off=n_off, p_cross=p_cross, p_bit=p_bit,
                                       p_act=p_act, seed=seed, window=window)}

    def snapshot(g):
        hist["gens"].append({"gen": g, "fit": list(map(float, fit)), "age": list(age), "id": list(ids),
                             "born": list(born), "parents": [list(p) for p in parents],
                             "cfg": [list(decode(c)) for c in pop], "chrom": [c.tolist() for c in pop],
                             "n_evals": n_evals})
        f = np.array(fit)
        log(f"gen {g:2d} | mean {f.mean():.4f} | best {f.max():.4f} {decode(pop[int(f.argmax())])} | evals {n_evals}")

    snapshot(0)
    for g in range(1, n_gen + 1):
        # 1) parent selection (roulette) and variation
        sel = roulette(fit, n_off, rng, window=window)
        kids, kid_par = [], []
        for i in range(0, n_off, 2):
            a, b = pop[sel[i]], pop[sel[i + 1]]
            if rng.random() < p_cross:
                c1, c2, _ = one_point_crossover(a, b, rng)
            else:
                c1, c2 = a.copy(), b.copy()
            kids += [mutate(c1, rng, p_bit, p_act), mutate(c2, rng, p_bit, p_act)]
            kid_par += [(ids[sel[i]], ids[sel[i + 1]])] * 2
        kid_fit = [fitness_fn(*decode(c)) for c in kids]
        n_evals += len(kids)
        # 2) age-based survivor selection: everybody ages, the n_off oldest die (random tie-break), kids take their place
        age = [a + 1 for a in age]
        order = sorted(range(pop_size), key=lambda i: (-age[i], rng.random()))
        for slot, kid, kf, kp in zip(order[:n_off], kids, kid_fit, kid_par):
            pop[slot], fit[slot], age[slot], ids[slot], parents[slot], born[slot] = kid, kf, 0, next_id, kp, g
            next_id += 1
        snapshot(g)
    last = hist["gens"][-1]
    i = int(np.argmax(last["fit"]))
    hist["best_last_gen"] = {"B": last["cfg"][i][0], "act": last["cfg"][i][1], "fitness": last["fit"][i]}
    allf = [(f, tuple(c)) for gg in hist["gens"] for f, c in zip(gg["fit"], gg["cfg"])]
    bf, bc = max(allf)
    hist["best_ever"] = {"B": bc[0], "act": bc[1], "fitness": bf}
    return hist
