from datetime import datetime
import hashlib
from pathlib import Path

import numpy as np

from config_io import LoadedDesign
from state import State_Grid, Step, SummarySteps, SurfaceMesh

RESULT_FORMAT_VERSION = 1
CODE_VERSION_FILES = ("ballistics.py", "config.py", "config_io.py", "dsl.py", "geometry.py", "solver.py", "state.py")
STEP_COLUMNS = (
    "No", "t_s", "dt_s", "w_mm", "w_rem_mm", "Pc_bar", "Pc_max_bar", "Rt_mm", "At_cm2",
    "Ab_cm2", "Afix_cm2", "F_kN", "F_max_kN", "rb_mm_s", "rt_dot_mm_s", "mdot_kg_s",
    "m_prop_kg", "vol_m3", "Itot_kNs", "Isp_s", "Kn", "phase",
)
STEP_FIELD_CONVERSIONS = {
    "t_s": ("time_s", 1.0), "dt_s": ("dt_s", 1.0), "w_mm": ("web_m", 1e-3), "w_rem_mm": ("web_rem_m", 1e-3),
    "Pc_bar": ("pc_pa", 1e5), "Pc_max_bar": ("pc_max_pa", 1e5), "Rt_mm": ("r_throat_m", 1e-3),
    "At_cm2": ("throat_area_m2", 1e-4), "Ab_cm2": ("burning_area_m2", 1e-4), "Afix_cm2": ("fixed_area_m2", 1e-4),
    "F_kN": ("thrust_n", 1e3), "F_max_kN": ("thrust_max_n", 1e3), "rb_mm_s": ("rb_m_s", 1e-3),
    "rt_dot_mm_s": ("rt_dot_m_s", 1e-3), "mdot_kg_s": ("mdot_kg_s", 1.0), "m_prop_kg": ("m_prop_kg", 1.0),
    "vol_m3": ("vol_m3", 1.0), "Itot_kNs": ("total_impulse_ns", 1e3), "Isp_s": ("isp_s", 1.0), "Kn": ("kn", 1.0),
}

def code_version() -> str:
    root = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for name in CODE_VERSION_FILES:
        path = root / name
        hasher.update(name.encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]

def _unique_stamp(folder: Path, design: str) -> str:
    base = datetime.now().strftime("%Y%m%d.%H%M%S")
    stamp, n = base, 1
    while (folder / f"result.{design}.{stamp}.txt").exists() or (folder / f"mesh.{design}.{stamp}.npz").exists():
        stamp = f"{base}-{n}"
        n += 1
    return stamp

def _step_row(s: Step) -> str:
    values = {
        "No": f"{s.step_no:4d}", "t_s": f"{s.time_s:>16.12g}", "dt_s": f"{s.dt_s:>16.12g}",
        "w_mm": f"{s.web_m * 1e3:>16.12g}", "w_rem_mm": f"{s.web_rem_m * 1e3:>16.12g}",
        "Pc_bar": f"{s.pc_pa * 1e-5:>16.12g}", "Pc_max_bar": f"{s.pc_max_pa * 1e-5:>16.12g}",
        "Rt_mm": f"{s.r_throat_m * 1e3:>16.12g}", "At_cm2": f"{s.throat_area_m2 * 1e4:>16.12g}",
        "Ab_cm2": f"{s.burning_area_m2 * 1e4:>16.12g}", "Afix_cm2": f"{s.fixed_area_m2 * 1e4:>16.12g}",
        "F_kN": f"{s.thrust_n * 1e-3:>16.12g}", "F_max_kN": f"{s.thrust_max_n * 1e-3:>16.12g}",
        "rb_mm_s": f"{s.rb_m_s * 1e3:>16.12g}", "rt_dot_mm_s": f"{s.rt_dot_m_s * 1e3:>16.12g}",
        "mdot_kg_s": f"{s.mdot_kg_s:>16.12g}", "m_prop_kg": f"{s.m_prop_kg:>16.12g}",
        "vol_m3": f"{s.vol_m3:>16.12g}", "Itot_kNs": f"{s.total_impulse_ns * 1e-3:>16.12g}",
        "Isp_s": f"{s.isp_s:>16.12g}", "Kn": f"{s.kn:>16.12g}", "phase": f"{s.phase:<15}",
    }
    return " ".join(values[name] for name in STEP_COLUMNS)

def _parse_step_lines(lines: list[str]) -> list[Step]:
    rows = [line.split() for line in lines if line.strip()]
    if not rows:
        raise ValueError("empty steps block")
    header = rows[0]
    if tuple(header) != STEP_COLUMNS:
        raise ValueError(f"unexpected step columns: {header}")
    steps = []
    for row in rows[1:]:
        if len(row) != len(STEP_COLUMNS):
            raise ValueError(f"bad step row width: {row}")
        values = dict(zip(STEP_COLUMNS, row))
        step = Step(step_no=int(values["No"]), phase=values["phase"])
        for col, (attr, scale) in STEP_FIELD_CONVERSIONS.items():
            setattr(step, attr, float(values[col]) * scale)
        steps.append(step)
    return steps

def _save_meshes(path: Path, steps: list[Step]) -> bool:
    data = {}
    has_mesh = False
    for i, s in enumerate(steps):
        base_mesh = s.burn_mesh if s.burn_mesh is not None else s.fixed_mesh
        if base_mesh is None:
            continue
        has_mesh = True
        data[f"verts_{i}"] = base_mesh.verts
        data[f"burn_{i}"] = s.burn_mesh.faces if s.burn_mesh is not None else np.empty((0, 3), dtype=np.int32)
        data[f"fixed_{i}"] = s.fixed_mesh.faces if s.fixed_mesh is not None else np.empty((0, 3), dtype=np.int32)
    if not has_mesh:
        return False
    np.savez_compressed(path, **data)
    return True

def _load_meshes(path: Path, steps: list[Step]) -> None:
    with np.load(path) as data:
        for i, s in enumerate(steps):
            verts_key = f"verts_{i}"
            if verts_key not in data.files:
                continue
            verts = np.asarray(data[verts_key])
            burn_faces = np.asarray(data[f"burn_{i}"])
            fixed_faces = np.asarray(data[f"fixed_{i}"])
            if len(burn_faces) > 0:
                s.burn_mesh = SurfaceMesh(verts=verts, faces=burn_faces)
            if len(fixed_faces) > 0:
                s.fixed_mesh = SurfaceMesh(verts=verts, faces=fixed_faces)

def write_result_file(folder: Path, loaded: LoadedDesign, grid: State_Grid, steps: list[Step], summary: SummarySteps) -> Path:
    """Write a new timestamped result file and optional mesh archive without overwriting existing files."""
    if not steps:
        raise ValueError("Cannot write result file for empty step list")
    stamp = _unique_stamp(folder, loaded.name)
    result_path = folder / f"result.{loaded.name}.{stamp}.txt"
    mesh_name = f"mesh.{loaded.name}.{stamp}.npz"
    mesh_path = folder / mesh_name
    has_meshes = _save_meshes(mesh_path, steps)
    if not has_meshes:
        mesh_name = "none"

    dx, dy, dz = grid.spacing
    nx, ny, nz = grid.phi_burn_initial.shape
    last = steps[-1]
    dm_sdf = steps[0].m_prop_kg - last.m_prop_kg
    rho_p = (steps[0].m_prop_kg / steps[0].vol_m3) if steps[0].vol_m3 > 0.0 else 0.0
    webs = np.array([s.web_m for s in steps])
    areas = np.array([s.burning_area_m2 for s in steps])
    m_err_pct = (100.0 * (rho_p * float(np.trapz(areas, webs)) - dm_sdf) / dm_sdf) if dm_sdf > 0.0 else 0.0

    lines = [
        f"Format-Version: {RESULT_FORMAT_VERSION}",
        f"Code-Version: {code_version()}",
        f"Design: {loaded.name}",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Mesh-File: {mesh_name}",
        f"Grid: {nx} x {ny} x {nz} = {nx*ny*nz} voxels, spacing mm = ({dx * 1e3:.6f}, {dy * 1e3:.6f}, {dz * 1e3:.6f})",
        "",
    ]
    for filename, text in loaded.sources:
        lines.extend([f"=== BEGIN FILE {filename} ===", text.rstrip("\n"), f"=== END FILE {filename} ===", ""])
    lines.extend(["=== BEGIN STEPS ===", " ".join(STEP_COLUMNS), *(_step_row(s) for s in steps), "=== END STEPS ===", ""])
    lines.append(f"[SUMMARY] t_action = {summary.t_action_s:.6f} s | Pc_max = {last.pc_max_pa * 1e-5:.4f} bar | Pc_avg = {summary.pc_avg_pa * 1e-5:.4f} bar | F_max = {last.thrust_max_n * 1e-3:.4f} kN | F_avg = {summary.thrust_avg_n * 1e-3:.4f} kN | Itot = {last.total_impulse_ns * 1e-3:.4f} kN·s | Isp = {last.isp_s:.2f} s | dm_err = {m_err_pct:+.3f}%")
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result_path

def _parse_result_text(text: str) -> tuple[dict[str, str], dict[str, str], list[Step]]:
    lines = text.splitlines()
    header: dict[str, str] = {}
    blocks: dict[str, str] = {}
    step_lines: list[str] = []
    i = 0
    while i < len(lines) and not lines[i].startswith("=== BEGIN "):
        line = lines[i].strip()
        if line:
            if ":" not in line:
                raise ValueError(f"bad result header line: {line!r}")
            key, val = line.split(":", 1)
            header[key.strip()] = val.strip()
        i += 1
    while i < len(lines):
        line = lines[i]
        if line.startswith("=== BEGIN FILE "):
            filename = line[len("=== BEGIN FILE "):-len(" ===")]
            i += 1
            buf = []
            end_marker = f"=== END FILE {filename} ==="
            while i < len(lines) and lines[i] != end_marker:
                buf.append(lines[i])
                i += 1
            if i >= len(lines):
                raise ValueError(f"unterminated file block {filename!r}")
            blocks[filename] = "\n".join(buf)
            i += 1
        elif line == "=== BEGIN STEPS ===":
            i += 1
            while i < len(lines) and lines[i] != "=== END STEPS ===":
                step_lines.append(lines[i])
                i += 1
            if i >= len(lines):
                raise ValueError("unterminated steps block")
            i += 1
        else:
            i += 1
    return header, blocks, _parse_step_lines(step_lines)

def load_matching_result(folder: Path, design: str, sources: tuple[tuple[str, str], ...], current_code_version: str, require_meshes: bool) -> tuple[Path, list[Step]] | None:
    """Return newest result file matching current source files/settings, optionally with meshes."""
    current_source_map = {filename: text.strip() for filename, text in sources}
    for path in sorted(folder.glob(f"result.{design}.*.txt"), reverse=True):
        try:
            header, blocks, steps = _parse_result_text(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            continue
        if header.get("Format-Version") != str(RESULT_FORMAT_VERSION) or header.get("Code-Version") != current_code_version:
            continue
        if {name: text.strip() for name, text in blocks.items()} != current_source_map:
            continue
        if require_meshes:
            mesh_name = header.get("Mesh-File", "none")
            mesh_path = folder / mesh_name
            if mesh_name == "none" or not mesh_path.is_file():
                continue
            try:
                _load_meshes(mesh_path, steps)
            except (OSError, ValueError, KeyError):
                continue
        return path, steps
    return None
