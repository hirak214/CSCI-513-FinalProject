"""Architecture diagram for report section 4 and the slides.  python report/figures/make_architecture.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, MUTED, RED = "#1f2933", "#52606d", "#bf360c"
SIM, PER, COMM, COORD, FORM = "#e3f2fd", "#e8f5e9", "#fff8e1", "#f3e5f5", "#fbe9e7"

fig, ax = plt.subplots(figsize=(12, 6.4), dpi=200)
ax.set_xlim(0, 120)
ax.set_ylim(-6, 62)
ax.axis("off")


def box(x, y, w, h, title, lines, fc, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=INK, lw=1.1))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=fs, weight="bold", color=INK)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 5.3 - i * 2.6, l, ha="center", va="top", fontsize=7.3, color=MUTED)


def arrow(p0, p1, color=INK, ls="-", head=True):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>" if head else "-", mutation_scale=11, lw=1.2, color=color,
                                 linestyle=ls, shrinkA=1, shrinkB=1))


def label(x, y, s, color=INK, fs=7.2):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=color, bbox=dict(fc="white", ec="none", pad=0.5))


def group(x, w, title, ec, fc, tc):
    ax.add_patch(FancyBboxPatch((x, 1), w, 60, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec=ec, lw=1, ls="--"))
    ax.text(x + w / 2, 59.4, title, ha="center", fontsize=8.5, color=tc, weight="bold")


group(1, 33, "SIMULATOR  (owns ground truth)", "#90caf9", "#f5f9ff", "#1565c0")
box(3, 40.5, 29, 16, "Camera + compositor", ["1280x960, HFOV 62.4°, 40 m (3.8 cm/px)", "homography render of orthophoto",
                                              "HERIDAL person + distractor crops", "colour match, shadow, blur, noise, JPEG"], SIM)
box(3, 22, 29, 15.5, "World + fleet", ["LINZ post-cyclone orthophoto, 0.1 m/px", "kinematic drones, wind gusts",
                                        "nav noise: GNSS 2.12 m, AHRS 1°/2°", "fault injector, 10 Hz trace"], SIM)
box(3, 3.5, 29, 15.5, "Scenario generator", ["map size, NFZs, obstacles, seed", "victims + distractors (GT)",
                                             "reachable-cell grid"], SIM)

group(41, 30, "SCOUT  (x3, onboard)", "#a5d6a7", "#f6fbf6", "#2e7d32")
box(43, 40.5, 26, 16, "Person detector", ["YOLO11 fine-tuned on HERIDAL", "image in, boxes + scores out",
                                           "never sees ground truth"], PER)
box(43, 22, 26, 15.5, "Geotag + per-look tags", ["pixel ray to ground (pinhole)", "Jacobian covariance",
                                                  "Mahalanobis gate + Hungarian", "calibrated confidence"], PER)
box(43, 3.5, 26, 15.5, "Scout controller", ["follows lanes / tasks", "telemetry 5 Hz = heartbeat",
                                            "store and forward tags"], PER)

box(76, 3.5, 15, 15.5, "Comms channel", ["up: Tag, Telemetry,", "LookCoverage", "down: Task,", "Heartbeat, Ack"],
    COMM, fs=8.5)
box(96, 30, 22, 26.5, "Coordinator", ["tag fusion + dedup", "coverage tracking", "task allocation",
                                       "heartbeat failure detection", "reassignment", "(Hirak + Abhinav)"], COORD)
box(96, 3.5, 22, 22, "STL monitors", ["RTAMT on the 10 Hz trace", "separation, NFZ,", "coverage by T_max,",
                                       "fault recovery", "falsification (Hirak)"], FORM)

arrow((32.4, 49), (42.6, 49)); label(37.5, 51, "frame")
arrow((32.4, 30), (42.6, 30)); label(37.5, 32, "nav est.")
arrow((42.6, 12), (32.4, 26)); label(37.5, 17.2, "velocity\ncmd")
arrow((56, 40.1), (56, 37.9))
arrow((56, 21.6), (56, 19.4)); label(58.4, 20.5, "Tag")
arrow((69.4, 13), (75.6, 13))
arrow((75.6, 9), (69.4, 9))
arrow((89, 19.4), (100, 29.6))
arrow((98, 29.6), (87, 19.4))
ax.plot([17.5, 17.5, 107], [3.1, -2.2, -2.2], color=RED, lw=1.2, ls="--")
arrow((107, -2.2), (107, 3.1), color=RED, ls="--")
label(62, -2.2, "trace.csv + events (ground truth): STL monitors and scoring only", color=RED)
ax.text(60, -5.2, "Perception and the coordinator only receive images, navigation estimates and messages.",
        ha="center", fontsize=7.2, color=MUTED, style="italic")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"architecture.{ext}", bbox_inches="tight")
print(OUT / "architecture.png")
