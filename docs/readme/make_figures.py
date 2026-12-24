"""Figures of the README, drawn from result files; no model is trained or run.
Reads results/ here and, from the TerraWatch workspace, the archived forecasts of the dashboard (../website) and the area checks of the paper (../paper/extra/results_checks).
Run: python3 docs/readme/make_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; WS = REPO.parent; CHECKS = WS / "paper/extra/results_checks"
sys.path.insert(0, str(WS / "paper/scripts"))
from map_tools import outlines, shape_patch, states  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
LEVEL = {"none": "#DDE3DC", "moderate": "#F2C14E", "high": "#E8772E", "extreme": "#A61C28"}
INK, SOFT = "#24303A", "#9AA3AB"


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)


def five_days():
    """The five archived days: the level of every area, and the forest cells where VIIRS then saw a fire."""
    S = states(); proj = lambda x, y: (np.asarray(x) * np.cos(np.radians(21)), np.asarray(y))
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.6)); fig.subplots_adjust(0, .08, 1, .9, wspace=.0)
    for ax, f in zip(axs, sorted((WS / "website/backend/app/area_forecast_data").glob("2*.json"))):
        d = json.loads(f.read_text()); A = d["areas"]
        ax.add_patch(shape_patch([s["geometry"] for s in S], proj, fc="#F7F6F2", ec="none", zorder=0))
        for p in outlines([s["geometry"] for s in S], proj, .3): ax.add_patch(p)
        box = [np.stack(proj([b[0], b[2], b[2], b[0]], [b[1], b[1], b[3], b[3]]), -1) for b in (corner(a) for a in A)]
        ax.add_collection(PolyCollection(box, facecolors=[LEVEL[a["level"]] for a in A], edgecolors="white", linewidths=.15, zorder=1))
        c = np.array(d["fire_cells"], float); ax.scatter(*proj(c[:, 1], c[:, 0]), s=1.6, c="black", lw=0, zorder=5)
        rated = [a for a in A if a["level"] in ("high", "extreme")]; hit = sum(a["fire_detected"] for a in rated); fires = sum(a["fire_detected"] for a in A)
        ax.set_title(pd.Timestamp(d["date"]).strftime("%-d %B 2025"), fontsize=10, color=INK, pad=3)
        ax.text(.5, -.02, f"{hit} of {len(rated)} areas rated High or\nExtreme had a fire; {fires - hit} were missed", transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK)
        ax.set_xlim(*proj([69.5, 97.6], [0, 0])[0]); ax.set_ylim(7, 36.5); ax.set_aspect("equal"); ax.axis("off")
    fig.legend(handles=[Patch(fc=LEVEL[k], label=t) for k, t in (("none", "None, under 10%"), ("moderate", "Moderate, 10%"), ("high", "High, 30%"), ("extreme", "Extreme, 60% or more"))]
               + [Line2D([], [], marker="o", ls="", c="black", ms=2.5, label="forest cell where VIIRS saw a fire that day")], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, -.13), fontsize=8.5)
    save(fig, "five_days")


def corner(a):
    """West, south, east, north of an area of half a degree; the id is row * 1000 + column."""
    r, c = divmod(a["id"], 1000); return c / 2, r / 2, c / 2 + .5, r / 2 + .5


NAMES = {"xgboost_A": "XGBoost (used)", "lstm_A": "LSTM", "rf_A": "Random forest", "c2_A": "Graph network", "convlstm_A": "ConvLSTM", "c1_A": "ConvLSTM, attention", "mlp_A": "MLP", "cnn_A": "CNN",
         "lr_A": "Logistic regression", "ref_climatology": "Past frequency", "ref_persistence": "Today's fires again", "ref_fwi": "Fire Weather Index"}


def models():
    d = pd.read_csv(REPO / "results/intervals.csv"); print(d.to_string())
    fig, ax = plt.subplots(figsize=(6.6, 4.3)); keys = [k for k in NAMES if ((d.split == "test") & (d.group == k)).any()]; assert len(keys) == 12, keys
    for i, k in enumerate(keys):
        for split, off, c in (("test", -.16, "#A61C28"), ("blind", .16, "#2E6FB7")):
            r = d[(d.split == split) & (d.group == k)].iloc[0]; ax.plot([r.low, r.high], [i + off] * 2, c=c, lw=1.4, alpha=.45); ax.plot(r.auprc_seed_mean_pred, i + off, "o", c=c, ms=5)
    ax.axhline(8.5, c=SOFT, lw=.7, ls=":"); ax.set_yticks(range(12), [NAMES[k] for k in keys]); ax.invert_yaxis(); ax.set_xlim(0, .6); ax.set_xlabel("Average precision, with 95% interval"); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", c="#A61C28", label="2025, the 17 states"), Line2D([], [], marker="o", c="#2E6FB7", label="2025, three states never trained on")], frameon=False, loc="lower right", fontsize=8.5)
    save(fig, "models")


def rules():
    """Does the Extreme level beat simple rules that flag as many area-days?"""
    names = {"full model": "This forecast (Extreme)", "fire history only": "Same model, fire history only", "persistence": "Most fire cells today", "recency (7 days)": "Most fire cells this week", "climatology": "Past frequency"}
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.7), sharey=False); fig.subplots_adjust(wspace=.75)
    for ax, f, t in zip(axs, ("areas.csv", "new_areas.csv"), ("All areas", "Areas with no fire on the day of the forecast")):
        d = pd.read_csv(CHECKS / f).set_index("rule"); d = d.loc[[k for k in names if k in d.index]]
        for i, (k, r) in enumerate(d.iterrows()):
            c = "#A61C28" if i == 0 else "#7C8790"; ax.plot([100 * r.lo, 100 * r.hi], [i, i], c=c, lw=1.6, alpha=.5); ax.plot(100 * r.hit_rate, i, "o", c=c, ms=7); ax.text(100 * r.hi + 1.5, i, f"{100 * r.hit_rate:.0f}%", va="center", color=c)
        ax.set_yticks(range(len(d)), [names[k] for k in d.index]); ax.invert_yaxis(); ax.set_xlim(25, 95); ax.set_ylim(len(d) - .5, -.5); ax.tick_params(axis="y", length=0); ax.set_title(t, loc="left", fontsize=10); ax.set_xlabel("Flagged areas that had a fire the next day (%)")
    save(fig, "against_rules")


def by_state():
    d = pd.read_csv(CHECKS / "states.csv"); full = {s["code"]: s["name"] for s in states()} if "name" in states()[0] else {}
    b = pd.read_csv(REPO / "results/blind/per_state.csv"); d["name"] = [full.get(s, s) for s in d.state]; d = d[d.positives >= 20].sort_values("ap", ascending=False)
    fig, ax = plt.subplots(figsize=(6.6, 4.1)); base = d.positives / d.cell_days
    ax.barh(range(len(d)), d.ap, color="#C9572B", height=.62); ax.plot(base, range(len(d)), "|", c="black", ms=9, mew=1.6)
    for i, v in enumerate(d.ap): ax.text(v + .008, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(d)), d.name); ax.invert_yaxis(); ax.set_xlim(0, .8); ax.set_xlabel("Average precision in 2025 (black mark: what guessing would score)"); ax.tick_params(axis="y", length=0); print(b.head(2).to_string()); save(fig, "by_state")


five_days(); models(); rules(); by_state()
