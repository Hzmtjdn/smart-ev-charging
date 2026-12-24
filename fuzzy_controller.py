"""Fuzzy power allocator with a per-battery temperature cap."""
import numpy as np
from ev_sim import (N_CHARGERS, P_CHARGER_MAX, EFFICIENCY, T_AIR, T_LIMIT,
                    HEAT_COEF, COOL_COEF)

NAMES = ["easy", "hard", "temp_warm", "temp_hot", "w_hopeless", "w_easy", "rush_boost"]
HAND = [0.6, 1.0, 38.0, 44.0, 0.15, 0.5, 1.0]
GA_BEST = [0.647, 1.101, 36.393, 45.598, 0.01, 0.802, 1.73]


def falling(x, b, c):
    return float(np.clip((c - x) / (c - b), 0, 1))


def rising(x, a, b):
    return float(np.clip((x - a) / (b - a), 0, 1))


def make_fuzzy_controller(params=GA_BEST, forecaster=None):
    easy, hard, warm, hot, w_hopeless, w_easy, boost = params
    history = []

    def controller(slots, p_grid):
        occ = [i for i, c in enumerate(slots) if c]
        power = np.zeros(N_CHARGERS)
        history.append(P_CHARGER_MAX * len(occ))
        if not occ:
            return power
        demand = (forecaster.predict(history, len(occ), len(history))
                  if forecaster else history[-1])
        crowd = rising(demand / p_grid, 0.7, 1.1)
        score, caps = [], []
        for i in occ:
            car = slots[i]
            need = max(0, 0.95 - car.soc) * car.capacity / (P_CHARGER_MAX * EFFICIENCY) * 60
            urgency = need / max(car.park_left, 1)     # above 1 = cannot finish
            is_easy = falling(urgency, easy, hard)
            is_hopeless = rising(urgency, 1.0, 1.3)
            is_tight = max(0, 1 - is_easy - is_hopeless)
            is_hot = rising(car.temp, warm, hot)
            rules = [(is_easy, w_easy), (is_tight, 1.0),
                     (is_hopeless, w_hopeless), (is_hot, w_hopeless)]
            s = sum(w * v for w, v in rules) / sum(w for w, _ in rules)
            s *= 1 + boost * crowd * falling(need, 30, 120)   # short jobs first
            score.append(max(s, 0.01))
            headroom = (T_LIMIT - car.temp + COOL_COEF * (car.temp - T_AIR)) / HEAT_COEF
            caps.append(min(P_CHARGER_MAX, np.sqrt(max(headroom, 0))))
        remaining, free, out = p_grid, list(range(len(occ))), [0.0] * len(occ)
        while free and remaining > 1e-9:
            total = sum(score[j] for j in free)
            full = [j for j in free if remaining * score[j] / total >= caps[j]]
            if not full:
                for j in free:
                    out[j] = remaining * score[j] / total
                break
            for j in full:
                out[j] = caps[j]
                remaining -= caps[j]
                free.remove(j)
        power[occ] = out
        return power

    return controller
