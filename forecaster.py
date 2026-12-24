"""Neural network: forecasts average demand around 60 minutes ahead."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import ev_sim
from ev_sim import N_CHARGERS, P_CHARGER_MAX, MINUTES, Car

HISTORY, HORIZON = 10, 60


def demand_curve(seed):
    """Power the plugged-in cars would draw if there were no supply limit."""
    arrivals = ev_sim.make_arrivals(seed)
    slots, k, demand = [None] * N_CHARGERS, 0, []
    for now in range(MINUTES):
        while k < len(arrivals) and arrivals[k][0] <= now:
            _, cap, soc, park = arrivals[k]
            k += 1
            if None in slots:
                slots[slots.index(None)] = Car(cap, soc, park, ev_sim.T_AIR)
        total = 0.0
        for c in slots:
            if c:
                c.step(P_CHARGER_MAX)
                total += P_CHARGER_MAX
        for i, c in enumerate(slots):
            if c and (c.full() or c.park_left <= 0):
                slots[i] = None
        demand.append(total)
    return np.array(demand)


def features(history, occupied, minute):
    h = np.array(history[-HISTORY:], float)
    h = np.pad(h, (HISTORY - len(h), 0), mode="edge")
    a = 2 * np.pi * minute / MINUTES
    return np.r_[h - h[-1], h[-1], N_CHARGERS - occupied, np.sin(a), np.cos(a)]


def dataset(seeds):
    X, y = [], []
    for s in seeds:
        d = demand_curve(s)
        for t in range(HISTORY, MINUTES - HORIZON):
            X.append(features(d[:t], d[t - 1] / P_CHARGER_MAX, t))
            y.append(d[t + HORIZON - 10:t + HORIZON].mean() - d[t - 1])
    return np.array(X), np.array(y)


class Forecaster:
    def __init__(self):
        X, y = dataset(range(100, 200))
        Xt, yt = dataset(range(300, 330))
        sc = StandardScaler().fit(X)
        net = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=800,
                           early_stopping=True, random_state=0).fit(sc.transform(X), y)
        self.mae = float(np.abs(net.predict(sc.transform(Xt)) - yt).mean())
        self.naive_mae = float(np.abs(yt).mean())
        # keep the weights so that one forecast per minute is fast
        self.mean, self.scale = sc.mean_, sc.scale_
        self.W, self.B = net.coefs_, net.intercepts_

    def predict(self, history, occupied, minute):
        a = (features(history, occupied, minute) - self.mean) / self.scale
        for w, b in zip(self.W[:-1], self.B[:-1]):
            a = np.maximum(a @ w + b, 0)
        return history[-1] + float((a @ self.W[-1] + self.B[-1])[0])
