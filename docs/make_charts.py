"""Draws the README charts from the measured results (docs/reports/). usage: python docs/make_charts.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
BG, INK, MUTE, GRID, OURS, AZ = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Segoe UI"], "text.color": INK, "svg.fonttype": "path"})


def bar(ax, y, v, h, col):
    """horizontal bar: square at the baseline, rounded at the data end"""
    px = ax.transData.inverted()
    w = abs(px.transform((5, 0))[0] - px.transform((0, 0))[0])
    ax.add_patch(Rectangle((0, y - h / 2), max(v - w, 0), h, color=col, lw=0, zorder=3))
    hh = abs(px.transform((0, 5))[1] - px.transform((0, 0))[1])
    ax.add_patch(FancyBboxPatch((max(v - 2 * w, 0), y - h / 2), min(2 * w, v), h, mutation_aspect=hh / w, lw=0, color=col,
                                boxstyle=f"round,pad=0,rounding_size={w}", zorder=3))


def chart(name, title, sub, rows, series, xmax, unit, note, h=0.34, left=0.25, lab="{:.1f}"):
    """rows: [(label, [value per series])]; series: [(name, colour)]"""
    H = 1.75 + len(rows) * (0.62 if len(series) > 1 else 0.44)
    fig = plt.figure(figsize=(9, H), facecolor=BG)
    legend = len(series) > 1
    ax = fig.add_axes([left, 0.62 / H, 0.95 - left, 1 - (1.72 if legend else 1.4) / H], facecolor=BG)
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    fig.canvas.draw()
    for i, (lb, vs) in enumerate(rows):
        for k, v in enumerate(vs):
            y = i + (k - (len(vs) - 1) / 2) * (h + 0.04)
            bar(ax, y, v, h if legend else 0.5, series[k][1])
            ax.text(v + xmax * 0.008, y, lab.format(v), va="center", fontsize=10.5, color=INK, weight="semibold" if k == 0 else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11, color=INK)
    ax.tick_params(length=0, colors=MUTE, labelsize=10)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=11, pad=8)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.03, 1 - 0.36 / H, title, fontsize=15, weight="bold", va="center")
    fig.text(0.03, 1 - 0.66 / H, sub, fontsize=10.5, color=MUTE, va="center")
    if legend:
        x = 0.03
        for n, c in series:
            fig.patches.append(FancyBboxPatch((x, 1 - 1.04 / H), 0.014, 0.13 / H, boxstyle="round,pad=0,rounding_size=0.002",
                                              transform=fig.transFigure, color=c, lw=0))
            t = fig.text(x + 0.02, 1 - 0.98 / H, n, fontsize=10.5, va="center")
            x = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + 0.025
    fig.text(0.03, 0.2 / H, note, fontsize=9, color=MUTE, va="center")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=170, facecolor=BG)
    plt.close(fig)


S2 = [("SkelaToF", OURS), ("Azure Kinect Body Tracking SDK", AZ)]
chart("accuracy_overview", "Lower joint error than the Azure Kinect Body Tracking SDK",
      "Mean 3D error of 12 joints after rigid alignment, in mm. Lower is better.",
      [("Motion-capture suit,\nsubjects 1–2", [45.8, 63.6]), ("Motion-capture suit,\nsubjects 3–4", [34.3, 47.2]),
       ("Front-camera clips", [50.6, 67.3]), ("Two people per room\n(people both found)*", [63.2, 70.5])], S2, 80, "mm",
      "Every frame, people not used for training. *EgoBody: Azure ran on depth with synthetic IR, which costs it about 7 mm.")
chart("accuracy_motion", "Lower error than Azure Kinect on every motion tested",
      "Mean 3D error of 12 joints in mm, UNIPD-BPE subjects 1–2, all cameras. Lower is better.",
      [(m, [a, b]) for m, a, b in (("T-pose", 36.8, 81.7), ("N-pose", 28.7, 55.0), ("Sit", 40.9, 65.3), ("Squat", 61.1, 85.2),
       ("Bend", 43.6, 62.9), ("Crossed arms", 51.1, 67.6), ("Wave", 44.4, 56.9), ("Walk", 48.2, 60.6), ("Point", 51.8, 62.3),
       ("Throw", 50.7, 58.4), ("Jump", 51.4, 58.4), ("Jog", 60.1, 61.8))], S2, 95, "mm",
      "15,131 frames, inertial suit as reference. Measured on the previous checkpoint (46.6 mm overall; the current one is 45.8 mm).", left=0.17)
chart("found_people", "Finds nearly everyone in two-person scenes",
      "Share of people found, EgoBody held-out people, in %. Higher is better.",
      [("70,837 people in\n35,436 frames", [99.9, 85.4])], S2, 108, "%",
      "The trade-off: SkelaToF raises 3.9 false people per 100 raw frames, Azure 0.07. The ID tracker then filters them.")
chart("inference_speed", "TensorRT FP16 makes the network 5.6× faster than plain PyTorch",
      "Latency of the frame model for one 640×576 frame on an RTX 5060, in ms. Lower is better.",
      [("PyTorch FP32", [25.02]), ("TensorRT FP32", [14.52]), ("ONNX Runtime FP16", [11.80]), ("PyTorch FP16", [11.17]), ("TensorRT FP16 (used)", [4.43])],
      [("", OURS)], 28, "ms", "Mean latency, batch 1. Accuracy: 46.67 mm in TensorRT FP16, 46.64 mm in PyTorch FP32.", left=0.22)
chart("jitter", "The temporal network cuts jitter by 62%",
      "Joint jitter on held-out clips (as defined in docs/reports/accuracy-results.md). Lower is better.",
      [("Frame model alone", [39.4]), ("With temporal network", [14.9])], [("", OURS)], 44, "",
      "Joint error also drops, from 37 mm to 35 mm.", left=0.23)
