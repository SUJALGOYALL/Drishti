"""Render the visible world and camera trajectory from a calibrated spatial replay."""

import argparse
import json
from pathlib import Path

import numpy as np


def render(run, output, seconds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (run / "visible-world.ply").open(encoding="ascii") as source:
        for line in source:
            if line.strip() == "end_header":
                break
        cloud = np.loadtxt(source, ndmin=2)
    with (run / "spatial-events.jsonl").open(encoding="utf-8") as source:
        frames = [row for line in source if (row := json.loads(line))["status"] == "matched"]
    selected = min(frames, key=lambda row: abs(row["clip_seconds"] - seconds))
    path = np.array([row["world_camera_m"] for row in frames])
    labels = ("World X (m)", "World Y (m)", "Height on world Z (m)")
    fig = plt.figure(figsize=(13, 6), facecolor="#f8fafc")
    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.12, top=0.85, wspace=0.16)
    top = fig.add_subplot(121)
    space = fig.add_subplot(122, projection="3d")
    color = cloud[:, 3:] / 255
    top.scatter(cloud[:, 0], cloud[:, 1], c=color, s=2, alpha=0.35, linewidths=0)
    path_color = "#1359aa"
    top.plot(*path[:, :2].T, ".-", color=path_color, label="Camera path")
    top.set(xlabel=labels[0], ylabel=labels[1], title="Top-down view")
    top.set_aspect("equal", adjustable="datalim")
    top.grid(alpha=0.2)
    origin = np.asarray(selected["world_camera_m"])
    forward = np.asarray(selected["viewer_axes"])[:, 2]
    top.quiver(*origin[:2], *forward[:2], color=path_color, scale=4, pivot="tail", label="Camera heading at selected time")
    objects = [obj for obj in selected["objects"] if obj["center_world_m"] is not None]
    for obj in objects:
        point = obj["center_world_m"]
        top.scatter(*point[:2], c="#bb451f", s=22, zorder=4)
    labels_by_distance = {}
    for obj in sorted(objects, key=lambda obj: obj["camera_range_m"]):
        labels_by_distance.setdefault(obj["label"], obj)
    for index, obj in enumerate(list(labels_by_distance.values())[:4]):
        point = obj["center_world_m"]
        top.annotate(obj["label"], point[:2], xytext=(6, 7 + 13 * (index % 2)),
                     textcoords="offset points", fontsize=8, color="#7c2d12",
                     bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})
    top.legend(loc="best", fontsize=8)
    space.scatter(*cloud[:, :3].T, c=color, s=1, alpha=0.35, linewidths=0)
    space.plot(*path.T, ".-", color=path_color)
    if objects:
        space.scatter(*np.array([obj["center_world_m"] for obj in objects]).T, c="#bb451f", s=18)
    space.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2], title="3D view of visible surfaces")
    space.set_box_aspect(np.maximum(0.1, np.ptp(cloud[:, :3], axis=0)))
    space.view_init(elev=27, azim=135)
    fig.suptitle(f"{run.name.replace('-', ' ').title()}  •  Objects at {selected['clip_seconds']:g} s", fontsize=16)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--at", type=float, default=10)
    args = parser.parse_args()
    render(args.run, args.output, args.at)


if __name__ == "__main__":
    main()
