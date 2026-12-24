"""Write a standalone comparison viewer for a Drishti reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np


def render(run):
    import open3d as o3d
    import plotly.graph_objects as go

    path = [json.loads(line) for line in (run / "camera-trajectory.jsonl").read_text().splitlines()]
    path = [row for row in path if row.get("in_mapping_interval", True)]
    positions = np.array([row["camera_to_world"] for row in path])[:, :3, 3]
    summary = json.loads((run / "summary.json").read_text())
    figure = go.Figure()
    for label, name in (("Dense reconstruction", "dense"), (f'{summary["models"]["sparse"]["fused_frames"]}-frame comparison', "sparse")):
        mesh = o3d.io.read_triangle_mesh(str(run / f"mesh-{name}.ply"))
        mesh = mesh.simplify_vertex_clustering(0.04)
        x, y, z = np.asarray(mesh.vertices).T
        i, j, k = np.asarray(mesh.triangles).T
        colors = np.rint(255 * np.clip(np.asarray(mesh.vertex_colors), 0, 1)).astype(np.uint8)
        figure.add_trace(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, name=label, vertexcolor=colors,
                                  flatshading=True, hoverinfo="skip", visible=name == "dense",
                                  lighting=dict(ambient=0.85, diffuse=0.7, specular=0.08)))
    figure.add_trace(go.Scatter3d(
        x=positions[:, 0], y=positions[:, 1], z=positions[:, 2], name="Camera path",
        mode="lines+markers", line=dict(color="#0075e6", width=4), marker=dict(size=2, color="#0075e6"),
        text=[f'{row["clip_seconds"]:.2f} s' for row in path],
        hovertemplate="Camera • %{text}<br>X %{x:.2f} m<br>Y %{y:.2f} m<br>Z %{z:.2f} m<extra></extra>"))
    figure.update_layout(
        title="Living-room reconstruction" if "living-room" in summary["clip"] else "Indoor reconstruction",
        paper_bgcolor="#f6f8fa", font=dict(family="Arial", color="#182230"),
        margin=dict(l=0, r=0, t=98, b=0), scene=dict(
            aspectmode="data", camera=dict(eye=dict(x=-1.55, y=-1.8, z=1.35)),
            xaxis=dict(title="World X (m)"), yaxis=dict(title="World Y (m)"), zaxis=dict(title="World Z (m)")),
        updatemenus=[dict(type="buttons", direction="right", x=0.015, y=1.075, buttons=[
            dict(label="Dense mesh", method="restyle", args=[{"visible": [True, False, True]}]),
            dict(label="Sparse mesh", method="restyle", args=[{"visible": [False, True, True]}]),
        ])])
    html = figure.to_html(full_html=True, include_plotlyjs=True, default_height="94vh",
                          config={"displaylogo": False, "scrollZoom": True})
    (run / "view-reconstruction.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    render(parser.parse_args().run)


if __name__ == "__main__":
    main()
