import time
import numpy as np
import ev_sim
from fuzzy_controller import make_fuzzy_controller, DEFAULT_PARAMS

# (name, low, high) for each gene the GA may change
GENES = [
    ("soc_low", 0.20, 0.50),
    ("soc_high", 0.55, 0.90),
    ("time_short", 30.0, 90.0),
    ("time_long", 100.0, 200.0),
    ("temp_warm", 33.0, 41.0),
    ("temp_hot", 41.0, 48.0),
    ("out_low", 0.00, 0.30),
    ("out_med", 0.30, 0.70),
    ("out_high", 0.70, 1.00),
]

POP_SIZE = 20
GENERATIONS = 20
ELITE = 4
MUTATION_RATE = 0.2
TRAIN_SEEDS = [11, 12, 13, 14]
TEST_SEEDS = [901, 902, 903, 904, 905]
DROP = dict(drop_at=240, drop_to=40.0)


def to_params(vec):
    p = dict(DEFAULT_PARAMS)
    for (name, lo, hi), v in zip(GENES, vec):
        p[name] = v
    p["reserve_frac"] = 0.0
    return p


def random_individual(rng):
    return np.array([rng.uniform(lo, hi) for _, lo, hi in GENES])


def repair(vec):
    """Keep every gene in range and the breakpoints in a sensible order."""
    v = np.array([min(max(x, lo), hi) for x, (_, lo, hi) in zip(vec, GENES)])
    if v[0] > v[1] - 0.1:
        v[0] = v[1] - 0.1
    if v[2] > v[3] - 20:
        v[2] = v[3] - 20
    if v[4] > v[5] - 2:
        v[4] = v[5] - 2
    return v


def score_log(log):
    over = max(0.0, max(log["max_temp"]) - 45.0)
    return (log["finished"]
            - 0.3 * log["unmet"]
            - 0.5 * log["turned_away"]
            - 2.0 * over)


def fitness(vec, seeds):
    ctrl_params = to_params(vec)
    total = 0.0
    for s in seeds:
        controller = make_fuzzy_controller(ctrl_params)   # no forecaster here
        log = ev_sim.run(controller, rate_per_hour=3.0, seed=s, **DROP)
        total += score_log(log)
    return total / len(seeds)


def evolve(seed=0):
    rng = np.random.default_rng(seed)
    pop = [random_individual(rng) for _ in range(POP_SIZE)]
    # start with the hand-made settings in the population too
    pop[0] = np.array([DEFAULT_PARAMS[g[0]] for g in GENES])
    best_curve = []
    start = time.time()

    for gen in range(GENERATIONS):
        scores = np.array([fitness(ind, TRAIN_SEEDS) for ind in pop])
        order = np.argsort(scores)[::-1]
        pop = [pop[i] for i in order]
        scores = scores[order]
        best_curve.append(float(scores[0]))
        print(f"Generation {gen + 1}: best score {scores[0]:.2f} "
              f"({time.time() - start:.0f} s)")

        new_pop = [p.copy() for p in pop[:ELITE]]
        while len(new_pop) < POP_SIZE:
            # tournament selection of two parents
            a = max(rng.choice(POP_SIZE // 2, 3), key=lambda i: -i)
            b = max(rng.choice(POP_SIZE // 2, 3), key=lambda i: -i)
            mix = rng.random(len(GENES))
            child = mix * pop[a] + (1 - mix) * pop[b]
            for k, (_, lo, hi) in enumerate(GENES):
                if rng.random() < MUTATION_RATE:
                    child[k] += rng.normal(0, 0.1 * (hi - lo))
            new_pop.append(repair(child))
        pop = new_pop

    return pop[0], best_curve


if __name__ == "__main__":
    from forecaster import Forecaster

    best, curve = evolve()
    print("\nBest settings found:")
    for (name, _, _), v in zip(GENES, best):
        print(f"  {name}: {v:.3f}")

    print("\nTest on unseen days:")
    f = Forecaster()
    rows = {"Equal sharing": [], "Fuzzy (hand-made)": [], "Fuzzy + GA": []}
    for s in TEST_SEEDS:
        runs = {
            "Equal sharing": ev_sim.equal_share,
            "Fuzzy (hand-made)": make_fuzzy_controller(
                dict(DEFAULT_PARAMS, reserve_frac=0.0)),
            "Fuzzy + GA": make_fuzzy_controller(to_params(best), forecaster=f),
        }
        for name, ctrl in runs.items():
            log = ev_sim.run(ctrl, rate_per_hour=3.0, seed=s, **DROP)
            rows[name].append((log["finished"], log["unmet"],
                               log["turned_away"], max(log["max_temp"]),
                               max(log["total_power"])))

    print("\nAverage over 5 unseen days")
    for name, vals in rows.items():
        a = np.mean(vals, axis=0)
        print(f"{name}: finished {a[0]:.1f}, unfinished {a[1]:.1f}, "
              f"turned away {a[2]:.1f}, max temp {a[3]:.1f} C, "
              f"peak {a[4]:.1f} kW")