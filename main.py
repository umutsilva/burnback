# AI, here is you mission. read this code. don't follow up with questions or give me code unless i ask for it.
#
# STANDING ORDERS: 
# don't delete these comments.
# don't cast into floats unless its necessary.
# flat folder (from config import ..., no leading dots).
# Pure SI internally (m, m^2, m^3, s, Pa, N, kg); Geo_* inputs in mm convert once in geometry.py.
# Display-only scaling (bar, kN, mm, cm^2, MPa) in console.py and viewer.py.
# pyvista only in viewer.py; Step holds SurfaceMesh | None, solve_burnback(..., build_meshes=...).
# No disconnected solid pockets; BLOWDOWN transition carries fixed_area_m2 and fixed_mesh.
# use a single empty line to separate functions and classes.
# use trapz instead of trapezoid.
# don't aggressively split lines into multiple lines. i can read long lines.
#
# TO DO:
# enable parametric optimization runs. 

import argparse
from pathlib import Path
import time

from config_io import LoadedDesign, discover_designs, load_design
from console import log_console_grid_ready, log_console_step, log_console_step_summary
from geometry import build_state_grid
from references import load_area_reference_data, load_reference_data
from results import code_version, load_matching_result, write_result_file
from solver import compute_event_markers, solve_burnback, summarize_steps
from viewer import DesignResults, ui_show_results

TIME_REF_COLORS = ("palegreen", "lightgreen", "teal", "khaki", "plum", "salmon")
WEB_REF_COLORS = ("forestgreen", "seagreen", "olive")

def load_design_references(folder: Path, design: str, geometry_id: str) -> tuple[tuple, tuple]:
    """Load time references for design and web-area reference for geometry."""
    refs = []
    prefix = f"time.{design}."
    for i, path in enumerate(sorted(folder.glob(f"time.{design}.*.txt"))):
        ident = path.name[len(prefix):-len(".txt")]
        ref = load_reference_data(str(path), f"Ref {ident}", TIME_REF_COLORS[i % len(TIME_REF_COLORS)])
        if ref is not None:
            refs.append(ref)

    ab_refs = []
    web_path = folder / f"webab.{geometry_id}.txt"
    if web_path.is_file():
        ref = load_area_reference_data(str(web_path), "Web Ab", WEB_REF_COLORS[0])
        if ref is not None:
            ab_refs.append(ref)
    return tuple(refs), tuple(ab_refs)

def run_design(folder: Path, design: str, show: bool, current_code_version: str) -> DesignResults | None:
    print(f"\n=== Design: {design} ===", flush=True)
    loaded = load_design(folder, design)
    cached = load_matching_result(folder, design, loaded.sources, current_code_version, require_meshes=show)
    if cached is not None:
        result_path, steps = cached
        print(f"[CACHE] Loaded {result_path.name}", flush=True)
        summary = summarize_steps(steps)
        log_console_step_summary(steps, summary)
    else:
        t0 = time.perf_counter()
        grid = build_state_grid(loaded.cfg)
        log_console_grid_ready(time.perf_counter() - t0, grid)
        steps = solve_burnback(loaded.cfg, grid, t0, on_step=log_console_step, build_meshes=show)
        summary = summarize_steps(steps)
        log_console_step_summary(steps, summary)
        output_path = write_result_file(folder, loaded, grid, steps, summary)
        print(f"[OUTPUT] {output_path}", flush=True)

    if not show:
        return None
    markers = compute_event_markers(steps)
    refs, ab_refs = load_design_references(folder, design, loaded.geometry_id)
    return DesignResults(name=design, steps=steps, summary=summary, markers=markers, refs=refs, ab_refs=ab_refs, casing_poly_zr=loaded.cfg.casing_poly_zr)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run burnback analysis for one or more motor designs.")
    parser.add_argument("designs", nargs="*", help="design ids to run (default: all design.*.txt in folder)")
    parser.add_argument("--show", action="store_true", help="build meshes and show interactive results")
    return parser.parse_args()

def main() -> None:
    folder = Path(__file__).resolve().parent
    args = parse_args()
    available = discover_designs(folder)
    if not available:
        raise SystemExit(f"No design.*.txt files found in {folder}")
    designs = args.designs or available
    unknown = sorted(set(designs) - set(available))
    if unknown:
        raise SystemExit(f"Unknown design(s): {', '.join(unknown)}. Available: {', '.join(available)}")
    current_code_version = code_version()
    shown = []
    for design in designs:
        result = run_design(folder, design, show=args.show, current_code_version=current_code_version)
        if result is not None:
            shown.append(result)
    if shown:
        ui_show_results(shown)

if __name__ == "__main__":
    main()
