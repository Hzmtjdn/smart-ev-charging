"""Genetic algorithm that tunes the fuzzy settings (takes several minutes)."""
import multiprocessing as mp
import numpy as np
import ev_sim
from fuzzy_controller import make_fuzzy_controller, NAMES, HAND

LIMITS = [(.3, .8), (.85, 1.2), (33, 41), (42, 46), (.01, .4), (.2, .9), (0, 4)]
LO = np.array([a for a, _ in LIMITS])
HI = np.array([b for _, b in LIMITS])


def score(L):
    return (L["finished"] - 0.3 * L["unmet"] - 0.5 * L["turned_away"]
            + 0.02 * L["energy_kwh"] - 2 * max(0, max(L["max_temp"]) - 45.05))


def fitness(v):
    return np.mean([score(ev_sim.run(make_fuzzy_controller(v), s)) for s in range(11, 23)])


if __name__ == "__main__":
    r = np.random.default_rng(0)
    pop = [np.array(HAND)] + [r.uniform(LO, HI) for _ in range(19)]
    with mp.Pool() as pool:
        for gen in range(12):
            fit = pool.map(fitness, pop)
            order = np.argsort(fit)[::-1]
            pop = [pop[i] for i in order]
            print(f"Generation {gen + 1}: best score {fit[order[0]]:.2f}", flush=True)
            new = pop[:4]
            while len(new) < 20:
                a, b = r.integers(0, 10, 3).min(), r.integers(0, 10, 3).min()
                mix = r.random(len(LO))
                child = mix * pop[a] + (1 - mix) * pop[b]
                child += (r.random(len(LO)) < 0.2) * r.normal(0, 0.1 * (HI - LO))
                new.append(np.clip(child, LO, HI))
            pop = new
    print({n: round(float(v), 3) for n, v in zip(NAMES, pop[0])})
