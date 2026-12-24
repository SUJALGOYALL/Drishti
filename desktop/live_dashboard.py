"""Panels for inspecting live detections, relative measurements and 3D points."""

import tkinter as tk
from tkinter import ttk


def estimate_text(number):
    return "—" if number is None else f"~{number:.2f}"


def vector_text(vector):
    return "—" if vector is None else ", ".join(f"{value:+.2f}" for value in vector)


def add_table(parent, columns):
    tree = ttk.Treeview(parent, columns=[column[0] for column in columns], show="headings", selectmode="browse")
    scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    for name, title, width in columns:
        tree.heading(name, text=title)
        tree.column(name, width=width, minwidth=55)
    scroll.pack(side="right", fill="y")
    tree.pack(side="left", fill="both", expand=True)
    return tree


def update_table(table, rows):
    for old in table.get_children():
        if old not in rows:
            table.delete(old)
    for iid, values in rows.items():
        if table.exists(iid):
            table.item(iid, values=values)
        else:
            table.insert("", "end", iid=iid, values=values)


class LiveDashboard:
    def __init__(self, parent):
        self.data = None
        self.frame = ttk.Frame(parent, style="Panel.TFrame")
        self.status = tk.StringVar(value="Waiting for the first analyzed frame.")
        ttk.Label(self.frame, textvariable=self.status, style="PanelMuted.TLabel", wraplength=540).pack(anchor="w")
        ttk.Label(self.frame, text="Camera axes in meters   +X right   +Y up   +Z forward",
                  style="PanelMuted.TLabel").pack(anchor="w", pady=(3, 8))
        notebook = ttk.Notebook(self.frame)
        notebook.pack(fill="both", expand=True)
        self.detail = tk.StringVar()
        ttk.Label(self.frame, textvariable=self.detail, style="PanelMuted.TLabel",
                  wraplength=540).pack(anchor="w", pady=(6, 0))
        objects = ttk.Frame(notebook, style="Panel.TFrame")
        pairs = ttk.Frame(notebook, style="Panel.TFrame")
        point_view = ttk.Frame(notebook, style="Panel.TFrame")
        notebook.add(objects, text="Object coordinates")
        notebook.add(pairs, text="Between objects")
        notebook.add(point_view, text="3D view")
        self.objects = add_table(objects, (("label", "ID · Object", 106), ("pixels", "Center px", 82),
                                          ("region", "Image region", 80), ("xyz", "Est. X, Y, Z (m)", 126),
                                          ("range", "Lens (m)", 62), ("wearer", "Wearer (m)", 74)))
        self.pairs = add_table(pairs, (("pair", "From A → B", 145), ("xyz", "Est. B − A (m)", 120),
                                      ("image", "B − A (px)", 81), ("gap", "Centers (m)", 78),
                                      ("relative", "B relative to A", 109)))
        self.objects.bind("<<TreeviewSelect>>", self.selected_object)
        self.pairs.bind("<<TreeviewSelect>>", self.selected_pair)
        toolbar = ttk.Frame(point_view, style="Panel.TFrame")
        toolbar.pack(fill="x", pady=(4, 4))
        self.top = tk.BooleanVar(value=False)
        ttk.Radiobutton(toolbar, text="3D", variable=self.top, value=False, command=self.draw).pack(side="left")
        ttk.Radiobutton(toolbar, text="Top-down", variable=self.top, value=True, command=self.draw).pack(side="left")
        ttk.Label(toolbar, text="Blue points · outside detection masks", style="PanelMuted.TLabel").pack(side="right")
        self.canvas = tk.Canvas(point_view, background="#0b131e", highlightthickness=0, width=1, height=1)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        notebook.bind("<<NotebookTabChanged>>", lambda _: self.refresh_selection())
        self.notebook = notebook

    def refresh_selection(self):
        self.detail.set("")
        tab = self.notebook.index(self.notebook.select())
        if tab == 0:
            self.selected_object()
        elif tab == 1:
            self.selected_pair()
        self.draw()

    def selected_object(self, _event=None):
        selected = self.objects.selection()
        if not selected or not self.data:
            self.detail.set("")
            return
        obj = next((item for item in self.data["objects"] if str(item["track_id"]) == selected[0]), None)
        if obj is None:
            return
        label = f"#{obj['track_id']} {obj['label']}"
        if obj["surface_review_candidate"]:
            label += " (surface candidate)"
        if obj["camera_xyz_m"] is None:
            reason = (obj["depth_status"] or "awaiting depth").replace("_", " ")
            self.detail.set(f"{label}  ·  {reason}")
        else:
            self.detail.set(f"{label}  ·  Est. bearing {obj['azimuth_deg']:+.1f}°"
                            f"  ·  Est. elevation {obj['elevation_deg']:+.1f}°")

    def selected_pair(self, _event=None):
        selected = self.pairs.selection()
        if not selected or not self.data:
            self.detail.set("")
            return
        labels = {item["track_id"]: item["label"] for item in self.data["objects"]}
        pair = next((item for item in self.data["relationships"] if f"{item['from']}:{item['to']}" == selected[0]), None)
        if pair:
            a, b = pair["from"], pair["to"]
            self.detail.set(f"#{b} {labels[b]} relative to #{a} {labels[a]}  ·  "
                            f"{pair['heading'] or 'No resolved 3D direction'}  ·  Center gap {estimate_text(pair['separation_m'])} m")

    def update(self, data, status):
        self.data = data
        self.status.set(status)
        objects = data["objects"] if data else []
        pairs = data["relationships"] if data else []
        names = {obj["track_id"]: f"#{obj['track_id']} {obj['label']}" for obj in objects}
        update_table(self.objects, {str(obj["track_id"]): (
            names[obj["track_id"]] + (" ?" if obj["surface_review_candidate"] else ""),
            ", ".join(f"{value:.0f}" for value in obj["center_px"]),
            obj["region"], vector_text(obj["camera_xyz_m"]), estimate_text(obj["camera_range_m"]),
            estimate_text(obj["wearer_range_m"]),
        ) for obj in objects})
        update_table(self.pairs, {f"{pair['from']}:{pair['to']}": (
            f"{names[pair['from']]} → {names[pair['to']]}", vector_text(pair["delta_xyz_m"]),
            ", ".join(f"{value:+.0f}" for value in pair["delta_image_px"]), estimate_text(pair["separation_m"]),
            pair["heading"] or "—",
        ) for pair in pairs})
        self.refresh_selection()

    def draw(self, _event=None):
        canvas = self.canvas
        if not canvas.winfo_viewable():
            return
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        objects = [obj for obj in (self.data["objects"] if self.data else []) if obj["camera_xyz_m"] is not None]
        cloud = self.data["sampled_scene_xyz_m"] if self.data else []
        if not objects and not cloud:
            canvas.create_text(width / 2, height / 2, text="Waiting for usable depth estimates", fill="#a7bbcc")
            return
        points = [*cloud, *(obj["camera_xyz_m"] for obj in objects)]
        extent = max(1.0, *(abs(value) for obj in points for value in obj))
        origin = (0, 0, 0)
        top = self.top.get()

        def plane(point):
            x, y, z = point
            return (x, -z) if top else (x + 0.52 * z, -y - 0.47 * z)

        axes = [((extent, 0, 0), "+X right", "#f4a77a"), ((0, 0, extent), "+Z forward", "#6ad5df")]
        if not top:
            axes.append(((0, extent * 0.6, 0), "+Y up", "#71dfb5"))
        projected = [plane(point) for point in [origin, *points, *(point for point, _, _ in axes)]]
        min_x, max_x = min(p[0] for p in projected), max(p[0] for p in projected)
        min_y, max_y = min(p[1] for p in projected), max(p[1] for p in projected)
        scale = max(1, min((width - 115) / max(0.5, max_x - min_x), (height - 76) / max(0.5, max_y - min_y)))

        def plot(point):
            x, y = plane(point)
            return 30 + (x - min_x) * scale, 30 + (y - min_y) * scale

        ox, oy = plot(origin)
        unclassified = set(self.data["unclassified_scene_point_indices"])
        for index, point in enumerate(cloud):
            x, y = plot(point)
            canvas.create_oval(x - 1.2, y - 1.2, x + 1.2, y + 1.2,
                               fill="#6693b9" if index in unclassified else "#897d65", outline="")
        for point, label, color in axes:
            x, y = plot(point)
            canvas.create_line(ox, oy, x, y, fill=color, width=2, arrow="last")
            canvas.create_text(x + 5, y - 10, anchor="w", fill=color, text=label)
        canvas.create_text(ox, oy + 14, text="Camera", fill="#edf5fb", anchor="nw")
        for obj in sorted(objects, key=lambda item: item["camera_xyz_m"][2], reverse=True):
            x, y = plot(obj["camera_xyz_m"])
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#e8d39e", outline="#0b131e")
            canvas.create_text(x + 7, y - 4, anchor="w", fill="#edf5fb", text=f"#{obj['track_id']} {obj['label']}")
