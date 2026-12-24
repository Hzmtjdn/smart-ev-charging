"""Control panel: smart controller and equal sharing on the same cars."""
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import ev_sim
from forecaster import Forecaster
from fuzzy_controller import make_fuzzy_controller

# name: (supply kW, supply during minute 240-330, traffic)
SCENARIOS = {
    "Grid drop (report case)": (36, 24, 1.0),
    "Normal day": (36, 36, 1.0),
    "Severe grid drop": (36, 15, 1.0),
    "Busy day": (36, 24, 1.5),
    "Large supply": (60, 60, 1.0),
}


class App:
    def __init__(self, root, forecaster):
        self.root, self.forecaster = root, forecaster
        self.running, self.job = False, None
        root.title("Smart EV Charging Load Balancer")

        left = ttk.Frame(root, padding=10)
        left.pack(side="left", fill="y")
        right = ttk.Frame(root, padding=10)
        right.pack(side="right", fill="both", expand=True)

        ttk.Label(left, text="Scenario").pack(anchor="w")
        self.scenario = tk.StringVar(value=next(iter(SCENARIOS)))
        box = ttk.Combobox(left, textvariable=self.scenario, state="readonly",
                           values=list(SCENARIOS), width=26)
        box.pack(anchor="w", pady=(0, 8))
        box.bind("<<ComboboxSelected>>", lambda e: self.load_scenario())

        self.supply = self.slider(left, "Supply limit (kW)", 15, 66)
        self.drop = self.slider(left, "Supply from minute 240 to 330 (kW)", 10, 66)
        self.traffic = self.slider(left, "Traffic level (press Reset)", 0.5, 2.0, 0.1)
        self.seed = self.slider(left, "Day number (press Reset)", 1, 50)
        self.speed = self.slider(left, "Speed (minutes per frame)", 1, 10)
        self.speed.set(3)
        self.seed.set(1)

        buttons = ttk.Frame(left)
        buttons.pack(anchor="w", pady=8)
        for text, command in (("Start", self.start), ("Stop", self.stop),
                              ("Reset", self.reset)):
            ttk.Button(buttons, text=text, command=command, width=8).pack(side="left")

        self.status = ttk.Label(left, text="")
        self.status.pack(anchor="w")
        self.forecast_label = ttk.Label(left, text="")
        self.forecast_label.pack(anchor="w", pady=(0, 8))

        self.results = self.table(right, ("Measure", "Smart", "Equal sharing"), 6, 170)
        self.chargers = self.table(
            right, ("Charger", "Battery %", "Temp C", "Power kW", "Minutes left"), 6, 110)

        self.fig = Figure(figsize=(8, 4.5), layout="constrained")
        self.ax_power, self.ax_temp = self.fig.subplots(2, 1, sharex=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.load_scenario()

    def slider(self, parent, text, low, high, step=1):
        ttk.Label(parent, text=text).pack(anchor="w")
        s = tk.Scale(parent, from_=low, to=high, resolution=step,
                     orient="horizontal", length=220)
        s.pack(anchor="w")
        return s

    def table(self, parent, columns, rows, width):
        t = ttk.Treeview(parent, columns=columns, show="headings", height=rows)
        for c in columns:
            t.heading(c, text=c)
            t.column(c, width=width, anchor="center")
        t.pack(fill="x", pady=(0, 8))
        return t

    def load_scenario(self):
        supply, drop, traffic = SCENARIOS[self.scenario.get()]
        self.supply.set(supply)
        self.drop.set(drop)
        self.traffic.set(traffic)
        self.reset()

    def reset(self):
        self.stop()
        seed, traffic = int(self.seed.get()), float(self.traffic.get())
        self.smart = ev_sim.Simulation(
            make_fuzzy_controller(forecaster=self.forecaster), seed, traffic)
        self.base = ev_sim.Simulation(ev_sim.equal_share, seed, traffic)
        self.demand = []
        self.status.config(text="Ready")
        self.draw()

    def start(self):
        if not self.running and not self.smart.done():
            self.running = True
            self.tick()

    def stop(self):
        self.running = False
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        if hasattr(self, "smart"):
            self.status.config(text="Stopped")

    def tick(self):
        for _ in range(int(self.speed.get())):
            if self.smart.done():
                break
            now = self.smart.now
            grid = self.drop.get() if 240 <= now < 330 else self.supply.get()
            self.smart.step(grid)
            self.base.step(grid)
            # demand if every car still plugged in asked for full power
            self.demand.append(ev_sim.P_CHARGER_MAX * sum(
                c is not None for c in self.smart.slots))
        self.draw()
        if self.smart.done():
            self.running = False
            self.status.config(text="Day finished")
        else:
            self.status.config(text=f"Running: minute {self.smart.now} of 480")
            self.job = self.root.after(100, self.tick)

    def draw(self):
        a, b = self.smart.log, self.base.log
        rows = [
            ("Cars finished", a["finished"], b["finished"]),
            ("Cars left unfinished", a["unmet"], b["unmet"]),
            ("Cars turned away", a["turned_away"], b["turned_away"]),
            ("Hottest battery (C)", f"{max(a['max_temp'], default=30):.1f}",
             f"{max(b['max_temp'], default=30):.1f}"),
            ("Peak power (kW)", f"{max(a['total_power'], default=0):.1f}",
             f"{max(b['total_power'], default=0):.1f}"),
            ("Energy delivered (kWh)", f"{a['energy_kwh']:.1f}", f"{b['energy_kwh']:.1f}"),
        ]
        self.fill(self.results, rows)

        cars = []
        for i, c in enumerate(self.smart.slots):
            if c:
                cars.append((i + 1, f"{100 * c.soc:.0f}", f"{c.temp:.1f}",
                             f"{self.smart.power[i]:.1f}", f"{c.park_left:.0f}"))
            else:
                cars.append((i + 1, "empty", "", "", ""))
        self.fill(self.chargers, cars)

        if self.demand:
            f = self.forecaster.predict(
                self.demand, round(self.demand[-1] / ev_sim.P_CHARGER_MAX), len(self.demand))
            self.forecast_label.config(
                text=f"Demand now: {self.demand[-1]:.0f} kW\n"
                     f"Forecast, about 1 hour ahead: {max(f, 0):.0f} kW")
        else:
            self.forecast_label.config(text="")

        p, t = self.ax_power, self.ax_temp
        p.clear()
        t.clear()
        p.plot(a["total_power"], label="Smart")
        p.plot(b["total_power"], label="Equal sharing", alpha=0.7)
        p.plot(a["grid_limit"], "--", color="black", label="Supply limit")
        p.set_ylabel("Total power (kW)")
        p.set_xlim(0, 480)
        p.set_ylim(0, 72)
        p.legend(loc="upper left", ncols=3, fontsize=8)
        t.plot(a["max_temp"], label="Smart")
        t.plot(b["max_temp"], label="Equal sharing", alpha=0.7)
        t.axhline(ev_sim.T_LIMIT, linestyle=":", color="red")
        t.set_ylim(28, 52)
        t.set_ylabel("Hottest battery (C)")
        t.set_xlabel("Minute")
        self.canvas.draw_idle()

    def fill(self, table, rows):
        table.delete(*table.get_children())
        for row in rows:
            table.insert("", "end", values=row)


if __name__ == "__main__":
    print("Training the neural network, the window opens when it is ready...")
    forecaster = Forecaster()
    root = tk.Tk()
    App(root, forecaster)
    root.mainloop()
