"""Draw tools/reach/reach_map_turn*.json as one picture: one small table-top map per container angle.
    python tools/reach/draw_reach_map.py   -> tools/reach/reach_map.png
Each square = where the container's centre starts (cm left of the mark across, cm closer to the robot down).
Filled = both hands can grip it there and carry it to the mark (laptop arms); empty = not possible."""
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OK, NO, INK, MUTED = "#2a7f62", "#e9e6df", "#222222", "#777777"

rows = []
for f in sorted(glob.glob(str(HERE / "reach_map_turn*.json"))):
    rows += json.loads(Path(f).read_text())["rows"]
turns = sorted({r["turn_deg"] for r in rows})
lefts = sorted({r["left_cm"] for r in rows})
closers = sorted({r["closer_cm"] for r in rows})

fig, axes = plt.subplots(1, len(turns), figsize=(2.3 * len(turns), 3.4), sharey=True)
for ax, t in zip(axes, turns):
    for r in (r for r in rows if r["turn_deg"] == t):
        ax.add_patch(plt.Rectangle((r["left_cm"] - 2.2, r["closer_cm"] - 1.7), 4.4, 3.4,
                                   color=OK if r["ok"] else NO, lw=0))
    ax.plot(0, 0, marker="+", color=INK, ms=10, mew=1.5)
    n_ok = sum(r["ok"] for r in rows if r["turn_deg"] == t)
    n = sum(1 for r in rows if r["turn_deg"] == t)
    ax.set_title(f"turned {t:+d}°\n{n_ok}/{n} possible", fontsize=9, color=INK)
    ax.set_xlim(max(lefts) + 3, min(lefts) - 3)          # left of the mark drawn on the left, as seen from the robot
    ax.set_ylim(max(closers) + 3, min(closers) - 3)      # closer to the robot drawn lower
    ax.set_xticks(lefts[::2])
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("cm left of the mark", fontsize=7, color=MUTED)
axes[0].set_ylabel("cm closer to the robot", fontsize=8, color=MUTED)
fig.suptitle("Where the container can start: both hands grip + carry to the mark (+ = the mark)", fontsize=10, color=INK)
fig.tight_layout()
out = HERE / "reach_map.png"
fig.savefig(out, dpi=150)
print(out)
