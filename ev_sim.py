"""EV charging simulator: physics, rush-hour traffic and equal-sharing baseline."""
import numpy as np

N_CHARGERS = 6
P_CHARGER_MAX = 11.0      # kW per charger
P_GRID_MAX = 36.0         # kW total supply
P_GRID_DROP = 24.0        # kW during the disturbance (minute 240 to 330)
EFFICIENCY = 0.92
T_AIR = 30.0              # deg C
T_LIMIT = 45.0            # battery temperature limit, deg C
HEAT_COEF = 0.003         # deg C per minute per kW squared
COOL_COEF = 0.02          # per minute
MINUTES = 480


class Car:
    def __init__(self, capacity, soc, park_minutes, temp):
        self.capacity, self.soc = capacity, soc
        self.park_left, self.temp = park_minutes, temp

    def full(self):
        return self.soc >= 0.95

    def step(self, power):
        self.soc = min(1.0, self.soc + power * EFFICIENCY / 60 / self.capacity)
        self.temp += HEAT_COEF * power ** 2 - COOL_COEF * (self.temp - T_AIR)
        self.park_left -= 1


def arrival_rate(t):
    """Cars per hour: quiet base with a morning and an evening rush."""
    return 1.0 + 7 * np.exp(-((t - 90) / 40) ** 2) + 7 * np.exp(-((t - 330) / 40) ** 2)


def make_arrivals(seed, traffic=1.0):
    """Same seed gives the same cars. traffic scales how many cars arrive."""
    r = np.random.default_rng(seed)
    out, t = [], 0.0
    while True:
        t += r.exponential(60 / (8.0 * traffic))
        if t >= MINUTES:
            return out
        if r.random() < arrival_rate(t) / 8.0:
            out.append((t, r.uniform(30, 60), r.uniform(0.1, 0.6), r.uniform(60, 240)))


def equal_share(slots, p_grid):
    """Baseline: split the supply equally between occupied chargers."""
    active = [i for i, c in enumerate(slots) if c]
    power = np.zeros(N_CHARGERS)
    if active:
        power[active] = min(P_CHARGER_MAX, p_grid / len(active))
    return power


class Simulation:
    """One day of the car park, advanced one minute at a time."""

    def __init__(self, controller, seed=1, traffic=1.0):
        self.controller = controller
        self.arrivals = make_arrivals(seed, traffic)
        self.temps = T_AIR + np.random.default_rng(seed + 5000).uniform(
            0, 4, len(self.arrivals))
        self.slots, self.k, self.now = [None] * N_CHARGERS, 0, 0
        self.power = np.zeros(N_CHARGERS)
        self.log = {"total_power": [], "max_temp": [], "grid_limit": [],
                    "finished": 0, "unmet": 0, "turned_away": 0, "energy_kwh": 0.0}

    def done(self):
        return self.now >= MINUTES

    def step(self, grid):
        log, slots = self.log, self.slots
        while self.k < len(self.arrivals) and self.arrivals[self.k][0] <= self.now:
            _, cap, soc, park = self.arrivals[self.k]
            if None in slots:
                slots[slots.index(None)] = Car(cap, soc, park, self.temps[self.k])
            else:
                log["turned_away"] += 1
            self.k += 1
        self.power = self.controller(slots, grid)
        for i, car in enumerate(slots):
            if car:
                car.step(self.power[i])
        total = float(self.power.sum())
        log["total_power"].append(total)
        log["grid_limit"].append(grid)
        log["max_temp"].append(max([c.temp for c in slots if c], default=T_AIR))
        log["energy_kwh"] += total / 60
        for i, car in enumerate(slots):
            if car and (car.full() or car.park_left <= 0):
                log["finished" if car.full() else "unmet"] += 1
                slots[i] = None
        self.now += 1


def run(controller, seed=1, disturbance=True):
    sim = Simulation(controller, seed)
    while not sim.done():
        drop = disturbance and 240 <= sim.now < 330
        sim.step(P_GRID_DROP if drop else P_GRID_MAX)
    return sim.log
