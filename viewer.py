from dataclasses import dataclass

import numpy as np
import pyvista as pv

from config import Poly2D
from references import AreaReferenceData, ReferenceData
from state import EventMarkers, Step, SummarySteps, SurfaceMesh

@dataclass
class DesignResults:
    name: str
    steps: list[Step]
    summary: SummarySteps
    markers: EventMarkers
    refs: tuple[ReferenceData, ...] = ()
    ab_refs: tuple[AreaReferenceData, ...] = ()
    casing_poly_zr: Poly2D | None = None

@dataclass
class LineChart:
    chart: pv.Chart2D
    vline: object
    marker: object

def to_polydata(mesh: SurfaceMesh | None) -> pv.PolyData | None:
    if mesh is None or len(mesh.faces) == 0:
        return None
    return pv.PolyData(mesh.verts, np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel())

def to_casing_polydata(poly_zr: Poly2D | None, n_seg: int = 64) -> pv.PolyData | None:
    """Revolve a closed 2D (z, r) [mm] casing contour around the z axis into a display surface in [m]."""
    if not poly_zr:
        return None
    profile = [(z * 1e-3, r * 1e-3) for z, r in poly_zr]
    edges = list(zip(profile, profile[1:] + profile[:1]))
    if sum(z0 * r1 - z1 * r0 for (z0, r0), (z1, r1) in edges) < 0.0:
        profile.reverse()
        edges = list(zip(profile, profile[1:] + profile[:1]))

    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    verts, faces = [], []
    for (z0, r0), (z1, r1) in edges:
        if r0 <= 0.0 and r1 <= 0.0:
            continue
        base = len(verts)
        verts.extend(np.column_stack((r0 * cos_a, r0 * sin_a, np.full(n_seg, z0))))
        verts.extend(np.column_stack((r1 * cos_a, r1 * sin_a, np.full(n_seg, z1))))
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            i0, i1, i2, i3 = base + k, base + k2, base + n_seg + k, base + n_seg + k2
            if r0 <= 0.0:
                faces.append((i0, i3, i2))
            elif r1 <= 0.0:
                faces.append((i0, i1, i3))
            else:
                faces.append((i0, i1, i3))
                faces.append((i0, i3, i2))
    if not faces:
        return None
    return pv.PolyData(np.asarray(verts), np.hstack((np.full((len(faces), 1), 3), np.asarray(faces))).ravel())

def to_throat_polydata(z_m: float, r_m: float, n_seg: int = 64) -> pv.PolyData | None:
    """Thin annular ring of radius r_m at axial plane z_m [m] marking the throat cross-section."""
    if r_m <= 0.0:
        return None
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    r_in = 0.94 * r_m
    verts = np.vstack((np.column_stack((r_in * cos_a, r_in * sin_a, np.full(n_seg, z_m))), np.column_stack((r_m * cos_a, r_m * sin_a, np.full(n_seg, z_m)))))
    faces = [(k, (k + 1) % n_seg, n_seg + (k + 1) % n_seg, n_seg + k) for k in range(n_seg)]
    return pv.PolyData(verts, np.hstack((np.full((n_seg, 1), 4), np.asarray(faces))).ravel())

def create_line_chart(x_vals: np.ndarray, y_vals: np.ndarray, title: str, x_label: str, y_label: str, y_color: str = "darkorange", overlays: tuple = (), event_markers: tuple = (), point_markers: tuple = (), hline_markers: tuple = ()) -> LineChart:
    chart = pv.Chart2D()
    chart.title, chart.x_label, chart.y_label, chart.grid = title, x_label, y_label, True

    x0 = x_vals.item(0) if len(x_vals) > 0 else 0.0
    y0 = y_vals.item(0) if len(y_vals) > 0 else 0.0

    x_candidates = [x_vals[-1]] if len(x_vals) > 0 else []
    x_candidates.extend(ox[-1] for ox, _, _, _, _ in overlays if len(ox) > 0)
    x_max = max([v for v in x_candidates if v > 0], default=1.0)

    y_candidates = [np.max(y_vals)] if len(y_vals) > 0 else []
    y_candidates.extend(np.max(oy) for _, oy, _, _, _ in overlays if len(oy) > 0)
    y_max = max(max(y_candidates, default=0.0) * 1.15, 1e-3)

    chart.x_range = [0.0, x_max]
    chart.y_range = [0.0, y_max]
    chart.line(x_vals, y_vals, color=y_color, width=2.5, label=y_label)
    chart.scatter(x_vals, y_vals, color=y_color, size=5, style="o")

    for ox, oy, o_label, o_color, o_style in overlays:
        chart.line(ox, oy, color=o_color, width=2.0, style=o_style, label=o_label)

    for x_ev, ev_label, ev_color in event_markers:
        if 0.0 < x_ev <= x_max:
            chart.line([x_ev, x_ev], [0.0, y_max], color=ev_color, width=1.6, style=":", label=ev_label)

    for y_val, h_label, h_color in hline_markers:
        chart.line([0.0, x_max], [y_val, y_val], color=h_color, width=1.6, style="-.", label=h_label)

    for px, py, pt_label, pt_color in point_markers:
        chart.scatter([px], [py], color=pt_color, size=11, style="d", label=pt_label)

    vline = chart.line([x0, x0], [0.0, y_max], color="dimgray", width=1.8, style="-.")
    marker = chart.scatter([x0], [y0], color=y_color, size=12, style="o")
    return LineChart(chart, vline, marker)

def ui_show_results(designs: list[DesignResults]) -> None:
    """Display one column per design with 3D grain and Ab/Pc/Thrust charts driven by a shared web slider."""
    designs = [d for d in designs if d.steps]
    if not designs:
        return

    pv.global_theme.allow_empty_mesh = True
    n_cols = len(designs)
    col_w, win_h = 420, 900
    win_w = max(1200, col_w * n_cols)
    plotter = pv.Plotter(shape=(4, n_cols), window_size=(win_w, win_h))
    plotter.set_background("white")

    states = []
    for col, d in enumerate(designs):
        steps = d.steps
        times = np.array([s.time_s for s in steps])
        pc_mpa = np.array([s.pc_pa * 1e-6 for s in steps])
        thrust_kn = np.array([s.thrust_n * 1e-3 for s in steps])
        webs_mm = np.array([s.web_m * 1e3 for s in steps])
        areas_cm2 = np.array([s.burning_area_m2 * 1e4 for s in steps])

        burn_polydata = [to_polydata(s.burn_mesh) for s in steps]
        fixed_polydata = [to_polydata(s.fixed_mesh) for s in steps]
        casing_polydata = to_casing_polydata(d.casing_poly_zr)
        z_aft_m = max(z for z, _ in d.casing_poly_zr) * 1e-3 if d.casing_poly_zr else max((float(np.max(s.burn_mesh.verts[:, 2])) for s in steps if s.burn_mesh is not None), default=0.0)
        throat_z_m = z_aft_m + 1e-3

        pc_overlays = tuple((r.time_s, r.pc_pa * 1e-6, f"{r.label} Pc [MPa]", r.color, "-") for r in d.refs)
        f_overlays = tuple((r.time_s, r.thrust_n * 1e-3, f"{r.label} F [kN]", r.color, "-") for r in d.refs)
        ab_overlays = tuple((r.web_m * 1e3, r.area_m2 * 1e4, f"{r.label} Ab [cm²]", r.color, "-") for r in d.ab_refs)
        pc_points = tuple((px, py * 1e-6, lbl, colr) for px, py, lbl, colr in d.markers.pc_points)
        f_points = tuple((px, py * 1e-3, lbl, colr) for px, py, lbl, colr in d.markers.f_points)
        web_events = tuple((wx * 1e3, lbl, colr) for wx, lbl, colr in d.markers.web_events)

        plotter.subplot(0, col)
        casing_actor = plotter.add_mesh(casing_polydata or pv.PolyData(), name=f"casing-{col}", color="blue", opacity=0.45, smooth_shading=True, reset_camera=False)
        burn_actor = plotter.add_mesh(burn_polydata[0] or pv.PolyData(), name=f"burn-{col}", color="orange", smooth_shading=True, reset_camera=False)
        fixed_actor = plotter.add_mesh(fixed_polydata[0] or pv.PolyData(), name=f"fixed-{col}", color="lightgray", opacity=0.45, reset_camera=False)
        throat_actor = plotter.add_mesh(to_throat_polydata(throat_z_m, steps[0].r_throat_m) or pv.PolyData(), name=f"throat-{col}", color="red", reset_camera=False)

        plotter.subplot(1, col)
        c_ab = create_line_chart(webs_mm, areas_cm2, f"{d.name}: Burning Area Ab(w)", "Web Burned [mm]", "Area Ab [cm²]", "darkorange", ab_overlays, web_events)
        plotter.add_chart(c_ab.chart)

        plotter.subplot(2, col)
        c_pc = create_line_chart(times, pc_mpa, f"{d.name}: Chamber Pressure Pc(t)", "Time [s]", "Pc [MPa]", "darkorange", pc_overlays, d.markers.time_events, pc_points)
        plotter.add_chart(c_pc.chart)

        plotter.subplot(3, col)
        f_avg_kn = d.summary.thrust_avg_n * 1e-3
        c_f_hlines = ((f_avg_kn, f"F_avg ({f_avg_kn:.2f} kN)", "slategray"),)
        c_f = create_line_chart(times, thrust_kn, f"{d.name}: Thrust F(t)", "Time [s]", "Thrust F [kN]", "darkorange", f_overlays, d.markers.time_events, f_points, c_f_hlines)
        plotter.add_chart(c_f.chart)

        states.append({"design": d, "webs_mm": webs_mm, "burn_polydata": burn_polydata, "fixed_polydata": fixed_polydata, "casing_polydata": casing_polydata, "throat_z_m": throat_z_m, "burn_actor": burn_actor, "fixed_actor": fixed_actor, "casing_actor": casing_actor, "throat_actor": throat_actor, "c_ab": c_ab, "c_pc": c_pc, "c_f": c_f})

    max_web_mm = max((max((float(np.max(st["webs_mm"])) for st in states), default=0.0), 1e-3))
    state = {"web_mm": 0.0, "show_edges": False, "show_burning": True, "show_fixed": True, "show_casing": True, "show_throat": True}

    def render_web(web_val: float) -> None:
        web_clip = np.clip(web_val, 0.0, max_web_mm)
        state["web_mm"] = web_clip
        for col, st in enumerate(states):
            i = int(np.argmin(np.abs(st["webs_mm"] - web_clip)))
            s = st["design"].steps[i]
            plotter.subplot(0, col)

            for actor, mesh, is_enabled in ((st["burn_actor"], st["burn_polydata"][i], state["show_burning"]), (st["fixed_actor"], st["fixed_polydata"][i], state["show_fixed"])):
                has_mesh = is_enabled and mesh is not None and mesh.n_points > 0
                actor.SetVisibility(has_mesh)
                if has_mesh:
                    actor.mapper.dataset = mesh
                    actor.prop.show_edges = state["show_edges"]

            casing_mesh = st["casing_polydata"]
            st["casing_actor"].SetVisibility(state["show_casing"] and casing_mesh is not None and casing_mesh.n_points > 0)

            throat_mesh = to_throat_polydata(st["throat_z_m"], s.r_throat_m)
            st["throat_actor"].SetVisibility(state["show_throat"] and throat_mesh is not None)
            if throat_mesh is not None:
                st["throat_actor"].mapper.dataset = throat_mesh

            lines = [st["design"].name, f"t = {s.time_s:.2f} s", f"w = {s.web_m * 1e3:.1f} mm", f"Pc = {s.pc_pa * 1e-6:.2f} MPa", f"F = {s.thrust_n * 1e-3:.2f} kN", f"At = {s.throat_area_m2 * 1e4:.2f} cm²", f"m_prop = {s.m_prop_kg:.2f} kg", f"phase = {s.phase}"]
            plotter.add_text("\n".join(lines), name=f"hud-{col}", position="left_edge", font_size=9, color="black")

            for dc, x_val, y_val in ((st["c_pc"], s.time_s, s.pc_pa * 1e-6), (st["c_f"], s.time_s, s.thrust_n * 1e-3), (st["c_ab"], s.web_m * 1e3, s.burning_area_m2 * 1e4)):
                dc.vline.update([x_val, x_val], dc.chart.y_range)
                dc.marker.update([x_val], [y_val])
        plotter.render()

    sub_w, sub_h = win_w / n_cols, win_h / 4
    plotter.subplot(3, n_cols - 1)
    slider_y = 0.068
    slider_b = 1.0
    slider_a = slider_b - 0.62
    slider = plotter.add_slider_widget(lambda val: render_web(val), [0.0, max_web_mm], value=0.0, title="Web [mm]", fmt="%.2f", pointa=(slider_a, slider_y), pointb=(slider_b, slider_y), interaction_event="always")

    plotter.subplot(0, n_cols - 1)
    box_size, right_pad, top_pad, row_gap = 22, 12, 10, 8
    box_x = sub_w - right_pad - box_size
    for i, (label, key, default_val) in enumerate((("Edges", "show_edges", False), ("Burning", "show_burning", True), ("Fixed", "show_fixed", True), ("casing", "show_casing", True), ("throat", "show_throat", True))):
        y_pos = sub_h - top_pad - box_size - i * (box_size + row_gap)
        plotter.add_checkbox_button_widget(lambda flag, k=key: (state.update({k: flag}), render_web(state["web_mm"])), value=default_val, position=(box_x, y_pos), size=box_size)
        label_x = (box_x - 10 - 6 * len(label)) / sub_w
        label_y = (y_pos + 2) / sub_h
        plotter.add_text(label, name=f"cb-label-{key}", position=(label_x, label_y), viewport=True, font_size=9, color="black")

    render_web(0.0)
    for col in range(n_cols):
        plotter.subplot(0, col)
        plotter.view_isometric()
        plotter.add_axes(viewport=(-0.04, 0.0, 0.16, 0.2))
    plotter.show()
