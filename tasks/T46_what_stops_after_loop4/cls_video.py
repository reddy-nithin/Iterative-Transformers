"""T46 extra: 4-panel video of how one typical test image's CLS changes over loops 0 to 10 (T31-a).
Input: results/cls_video_T31-a.npz from cls_video_data.py. Output: results/T31-a_cls_video.mp4 and .gif.

Panels
1. Raw CLS as an arrow, on the 2D plane that holds most of this image's CLS path (SVD, origin kept).
2. The classifier's view: the same direction with length removed; angle = real angle to the loop-10 direction.
3. Tug of war: this loop's attention part a, MLP part m and their sum d (the real update), drawn exactly in the
   plane of a and m (no projection loss); dashed = where CLS points.
4. Numbers: degrees turned per loop (this image and the median image), plus counters.

Run:  python tasks/T46_what_stops_after_loop4/cls_video.py [--npz PATH] [--out-dir DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
FPS, MOVE, HOLD, START_HOLD, END_HOLD = 15, 12, 8, 15, 30
EARLY, LATE = "tab:red", "tab:blue"
LABEL_NAME = {40: "lamp"}


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(u), unit(v)), -1, 1))))


def path_plane(x: np.ndarray) -> tuple[np.ndarray, float]:
    """2D coordinates of x_t on the plane that holds most of the path (origin kept), rotated so x_last is along +x
    and x_1 is above the axis. Returns coords (L+1, 2) and the share of squared length the plane keeps."""
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[:2]
    e1 = unit(basis.T @ (basis @ x[-1]))
    e2 = unit(basis.T @ (basis @ x[1]) - np.dot(basis.T @ (basis @ x[1]), e1) * e1)
    coords = np.stack([x @ e1, x @ e2], axis=1)
    kept = float((coords ** 2).sum() / (x ** 2).sum())
    return coords, kept


def tug_coords(a: np.ndarray, m: np.ndarray, x_prev: np.ndarray) -> dict:
    """a, m, d = a + m exactly in the plane of a and m: d along +x. Also where x_prev points in that plane."""
    d = a + m
    e1 = unit(d)
    e2 = unit(a - np.dot(a, e1) * e1)
    c = lambda v: np.array([np.dot(v, e1), np.dot(v, e2)])  # noqa: E731
    return {"a": c(a), "m": c(m), "d": c(d), "cls_dir": unit(c(x_prev)), "d_vs_cls": angle_deg(d, x_prev),
            "cos_am": float(np.dot(unit(a), unit(m)))}


def schedule(loops: int) -> list[tuple[int, float]]:
    """(loop t, progress 0..1 from t-1 to t) per frame."""
    frames = [(0, 1.0)] * START_HOLD
    for t in range(1, loops + 1):
        frames += [(t, (k + 1) / MOVE) for k in range(MOVE)] + [(t, 1.0)] * HOLD
    return frames + [(loops, 1.0)] * END_HOLD


def build(npz: Path, out_dir: Path) -> None:
    data = np.load(npz)
    x, a, m = data["x"], data["a"], data["m"]
    loops = a.shape[0]
    coords, kept = path_plane(x)
    tugs = [tug_coords(a[t], m[t], x[t]) for t in range(loops)]
    to_final = data["to_final_deg"]
    pred, label = data["pred"], int(data["label"])
    name = LABEL_NAME.get(label, f"class {label}")
    lim1 = np.abs(coords).max() * 1.15
    x_max = coords[:, 0].max()
    y_max = max(np.abs(coords[:, 1]).max(), 0.25 * x_max)
    lim3 = max(max(np.abs(t["a"]).max(), np.abs(t["m"]).max()) for t in tugs) * 1.25

    fig = plt.figure(figsize=(12.8, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.22, left=0.06, right=0.98, top=0.86, bottom=0.07)
    ax1, ax2, ax3, ax4 = (fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1))
    fig.suptitle(f"How CLS changes over the loops: one typical CIFAR-100 test image (a {name}), random-loop model "
                 "T31-a (2+1*)\nRed = loops 1 to 4, blue = loops 5 to 10. Its per-loop turns match the median of all "
                 "10,000 test images.", fontsize=11)

    def setup_cross(ax, lim, title, xlim=None, ylim=None):
        ax.clear()
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlim(*(xlim or (-lim, lim)))
        ax.set_ylim(*(ylim or (-lim, lim)))
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)

    def arrow(ax, start, end, color, lw=2.2, alpha=1.0, label=None):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                                                              shrinkA=0, shrinkB=0))
        if label:
            ax.text(end[0], end[1], " " + label, color=color, fontsize=9, alpha=alpha, va="center")

    def draw(frame: int) -> None:
        t, p = frames[frame]
        color = EARLY if t <= 4 else LATE
        # panel 1: raw CLS arrow
        setup_cross(ax1, lim1, f"1. Raw CLS (what the loop makes): direction and length\n"
                               f"flattened onto the plane that keeps {kept:.0%} of its path",
                    xlim=(-0.12 * x_max, 1.12 * x_max), ylim=(-0.45 * y_max, 1.25 * y_max))
        for s in range(max(0, t - 1) + (0 if p >= 1 else 0)):
            if s < t:
                arrow(ax1, (0, 0), coords[s], EARLY if 1 <= s <= 4 else (LATE if s > 4 else "grey"), lw=1.2,
                      alpha=0.25)
        tip = coords[max(t - 1, 0)] + p * (coords[t] - coords[max(t - 1, 0)]) if t else coords[0]
        arrow(ax1, (0, 0), tip, color if t else "grey", label=f"loop {t}")
        ax1.plot(coords[: t + 1, 0], coords[: t + 1, 1], ":", color="black", lw=0.8, alpha=0.5)
        ax1.text(0.02, 0.03, f"length {np.linalg.norm(x[t]) if p >= 1 else np.linalg.norm(tip):.1f}",
                 transform=ax1.transAxes, fontsize=9)
        # panel 2: classifier's view on the unit circle
        setup_cross(ax2, 1.25, "2. What the classifier reads (after the final LayerNorm): direction only\n"
                               "angle = real angle to where CLS points at loop 10")
        ax2.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey", lw=0.8, ls="--"))
        ang_prev, ang_now = to_final[max(t - 1, 0)], to_final[t]
        ang = ang_prev + p * (ang_now - ang_prev) if t else to_final[0]
        for s in range(1, t):
            th = np.radians(to_final[s])
            arrow(ax2, (0, 0), (np.cos(th), np.sin(th)), EARLY if s <= 4 else LATE, lw=1.0, alpha=0.25)
        if t:
            lo, hi = sorted((ang_now, ang_prev))
            ax2.add_patch(Wedge((0, 0), 0.5, lo, hi, color=color, alpha=0.25))
        th = np.radians(ang)
        arrow(ax2, (0, 0), (np.cos(th), np.sin(th)), color if t else "grey", label=f"loop {t}")
        ax2.plot([0, 1.2], [0, 0], "--", color="black", lw=0.8)
        ax2.text(0.6, -0.15, "loop-10 direction", fontsize=8, ha="center")
        if t:
            ax2.text(0.02, 0.03, f"turned {data['turn_deg'][t - 1]:.1f} deg this loop", transform=ax2.transAxes,
                     fontsize=10, color=color, weight="bold")
        # panel 3: tug of war
        setup_cross(ax3, lim3, "3. Inside the loop: attention push vs MLP push (exact, in their own plane)\n"
                               "their sum is the real CLS update; dashed = where CLS points")
        if t:
            g = tugs[t - 1]
            ax3.plot([0, g["cls_dir"][0] * lim3], [0, g["cls_dir"][1] * lim3], "--", color="black", lw=0.9)
            arrow(ax3, (0, 0), g["a"] * p, "tab:orange", label="attention")
            arrow(ax3, (0, 0), g["m"] * p, "tab:green", label="MLP")
            arrow(ax3, (0, 0), g["d"] * p, "black", lw=2.8, label="sum = update")
            ax3.text(0.02, 0.03, f"loop {t}: cos(attention, MLP) = {g['cos_am']:+.2f}; update points "
                                 f"{g['d_vs_cls']:.0f} deg from CLS", transform=ax3.transAxes, fontsize=9)
        # panel 4: numbers
        ax4.clear()
        steps = np.arange(1, loops + 1)
        ax4.plot(steps, data["median_turn_deg"], "-", color="grey", lw=1.2, label="median of 10,000 images")
        shown = steps[:t]
        ax4.plot(shown, data["turn_deg"][:t], "o-", color="black", ms=4, label=f"this image (a {name})")
        if t:
            ax4.plot([t], [data["turn_deg"][t - 1]], "o", color=color, ms=9)
        ax4.axvline(4.5, color="grey", ls=":", lw=1)
        ax4.set_xlim(0.5, loops + 0.5)
        ax4.set_ylim(0, 50)
        ax4.set_xlabel("Loop t")
        ax4.set_ylabel("Degrees the classifier's view turns this loop")
        ax4.set_title("4. The numbers", fontsize=10)
        ax4.grid(alpha=0.3)
        ax4.legend(fontsize=8, loc="upper right")
        if t:
            right = "right" if pred[t - 1] == label else "wrong"
            flips = "n/a" if t == 1 else f"{data['flips_pct'][t - 2]:.1f}%"
            ax4.text(0.38, 0.62, f"Loop {t}\nthis image: {right}, CLS length {np.linalg.norm(x[t]):.1f}\n"
                                 f"all images: top-1 {data['acc_pct'][t - 1]:.1f}%,\nanswers changing {flips}",
                     transform=ax4.transAxes, fontsize=10, va="center",
                     bbox=dict(boxstyle="round", fc="white", ec=color))

    frames = schedule(loops)
    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / FPS)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / "T31-a_cls_video.mp4"
    anim.save(mp4, writer=animation.FFMpegWriter(fps=FPS, bitrate=2400, extra_args=["-pix_fmt", "yuv420p"]), dpi=110)
    print(f"wrote {mp4}")
    gif = out_dir / "T31-a_cls_video.gif"
    anim.save(gif, writer=animation.PillowWriter(fps=FPS), dpi=70)
    print(f"wrote {gif}")
    draw(len(frames) - 1)
    fig.savefig(out_dir / "T31-a_cls_video_last_frame.png", dpi=110)
    draw(START_HOLD + (MOVE + HOLD) * 2 - 1)
    fig.savefig(out_dir / "T31-a_cls_video_loop2_frame.png", dpi=110)
    print(f"plane keeps {kept:.1%} of the path")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default=str(TASK_DIR / "results" / "cls_video_T31-a.npz"))
    parser.add_argument("--out-dir", default=str(TASK_DIR / "results"))
    args = parser.parse_args()
    build(Path(args.npz), Path(args.out_dir))
