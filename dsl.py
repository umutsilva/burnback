import math
from pathlib import Path
from typing import Literal

from config import Circle2D, Geo_XY_Finocyl, Geo_ZR_Grain, MotorConfig, ParaFid, ParaMot, ParaPro, Point2D, Poly2D, Sphere3D

FINOCYL_REQ_KEYS = frozenset({"n", "root", "tip", "r_tip", "z_begin", "z_end", "taper_deg", "phase_deg"})
FINOCYL_OPT_KEYS = frozenset({"r_fillet"})

def _parse_kv(tokens: list[str], required: frozenset[str], optional: frozenset[str], line_no: int, kind: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for tok in tokens:
        if "=" not in tok:
            raise ValueError(f"Line {line_no}: expected key=value in {kind}, got {tok!r}")
        key, val = tok.split("=", 1)
        if key in kv:
            raise ValueError(f"Line {line_no}: duplicate key {key!r} in {kind}")
        kv[key] = val
    missing = required - kv.keys()
    unknown = kv.keys() - (required | optional)
    if missing or unknown:
        raise ValueError(f"Line {line_no}: {kind} key mismatch (missing={sorted(missing)}, unknown={sorted(unknown)})")
    return kv

def _get_2d_point(points_2d: dict[str, Point2D], points_3d: dict[str, tuple[float, float, float]], pt_id: str, line_no: int, kind: str) -> Point2D:
    if pt_id in points_2d:
        return points_2d[pt_id]
    if pt_id in points_3d:
        raise ValueError(f"Line {line_no}: {kind} requires a 2D point, got 3D point {pt_id!r}")
    raise ValueError(f"Line {line_no}: unknown point {pt_id!r}")

def _parse_finocyl(tokens: list[str], line_no: int) -> Geo_XY_Finocyl:
    if len(tokens) < 3 or tokens[1] != "void":
        raise ValueError(f"Line {line_no}: finocyl requires '<id> void <key=val...>'")
    kv = _parse_kv(tokens[2:], FINOCYL_REQ_KEYS, FINOCYL_OPT_KEYS, line_no, "finocyl")
    num_fins, tip_radius_mm, r_fillet_mm = int(kv["n"]), float(kv["r_tip"]), float(kv.get("r_fillet", 0.0))
    z_begin, z_end, taper_deg = float(kv["z_begin"]), float(kv["z_end"]), float(kv["taper_deg"])
    if num_fins < 1 or z_begin == z_end or not (0.0 < taper_deg < 90.0) or r_fillet_mm < 0.0:
        raise ValueError(f"Line {line_no}: invalid finocyl parameters (n>=1, z_begin!=z_end, 0<taper_deg<90, r_fillet>=0)")

    ramp_len = tip_radius_mm / math.tan(math.radians(taper_deg))
    direction: Literal["aft", "fore"] = "aft" if z_begin > z_end else "fore"
    z_aft_mm, z_fore_mm = (z_begin, z_end - ramp_len) if direction == "aft" else (z_end + ramp_len, z_begin)

    return Geo_XY_Finocyl(num_fins=num_fins, half_width_root_mm=float(kv["root"]), half_width_tip_mm=float(kv["tip"]), tip_radius_mm=tip_radius_mm, z_fore_mm=z_fore_mm, z_aft_mm=z_aft_mm, z_taper_start_mm=z_end, taper_angle_deg=taper_deg, phase_deg=float(kv["phase_deg"]), dir=direction, r_fillet_mm=r_fillet_mm)

def parse_motor_dsl(text: str, pro: ParaPro = ParaPro(), mot: ParaMot = ParaMot(), fid: ParaFid = ParaFid()) -> MotorConfig:
    """Parse ASCII geometry DSL [mm, deg] into a MotorConfig."""
    points_2d: dict[str, Point2D] = {}
    points_3d: dict[str, tuple[float, float, float]] = {}
    solid_polys, void_polys, inhibitor_lines, inhibitor_polys = [], [], [], []
    casing_polys: list[Poly2D] = []
    void_circles: list[Circle2D] = []
    void_spheres_3d: list[Sphere3D] = []
    finocyls: list[Geo_XY_Finocyl] = []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "point":
            if len(tokens) not in (4, 5) or tokens[1] in points_2d or tokens[1] in points_3d:
                raise ValueError(f"Line {line_no}: invalid or duplicate point {tokens[1:]!r}")
            if len(tokens) == 4:
                points_2d[tokens[1]] = (float(tokens[2]), float(tokens[3]))
            else:
                points_3d[tokens[1]] = (float(tokens[2]), float(tokens[3]), float(tokens[4]))

        elif cmd == "polyline":
            if len(tokens) < 6 or tokens[2] not in ("solid", "void", "inhibitor", "casing") or tokens[3] not in ("closed", "open"):
                raise ValueError(f"Line {line_no}: invalid polyline syntax")
            role, closure = tokens[2], tokens[3]
            pts = tuple(_get_2d_point(points_2d, points_3d, pt_id, line_no, "polyline") for pt_id in tokens[4:])
            if closure == "closed" and len(pts) < 3:
                raise ValueError(f"Line {line_no}: closed polyline needs at least 3 points")
            if role in ("solid", "void", "casing") and closure != "closed":
                raise ValueError(f"Line {line_no}: {role} polyline must be closed")
            if role == "solid":
                solid_polys.append(pts)
            elif role == "void":
                void_polys.append(pts)
            elif role == "casing":
                casing_polys.append(pts)
            else:
                (inhibitor_polys if closure == "closed" else inhibitor_lines).append(pts)

        elif cmd == "line":
            if len(tokens) != 5 or tokens[2] != "inhibitor":
                raise ValueError(f"Line {line_no}: line requires '<id> inhibitor <pt0> <pt1>'")
            inhibitor_lines.append((_get_2d_point(points_2d, points_3d, tokens[3], line_no, "line"), _get_2d_point(points_2d, points_3d, tokens[4], line_no, "line")))

        elif cmd == "torus":
            if len(tokens) != 5 or tokens[2] != "void":
                raise ValueError(f"Line {line_no}: torus requires '<id> void <pt_id> <r_minor>'")
            z_c, r_c = _get_2d_point(points_2d, points_3d, tokens[3], line_no, "torus")
            void_circles.append((z_c, r_c, float(tokens[4])))

        elif cmd == "sphere":
            if len(tokens) != 5 or tokens[2] != "void":
                raise ValueError(f"Line {line_no}: sphere requires '<id> void <pt_id> <radius>'")
            pt_id, radius = tokens[3], float(tokens[4])
            if pt_id in points_2d:
                void_circles.append((*points_2d[pt_id], radius))
            elif pt_id in points_3d:
                void_spheres_3d.append((*points_3d[pt_id], radius))
            else:
                raise ValueError(f"Line {line_no}: unknown point {pt_id!r}")

        elif cmd == "finocyl":
            finocyls.append(_parse_finocyl(tokens[1:], line_no))

        else:
            raise ValueError(f"Line {line_no}: unknown statement {cmd!r}")

    if len(solid_polys) != 1:
        raise ValueError(f"Expected exactly 1 solid polyline, got {len(solid_polys)}")
    if len(casing_polys) > 1:
        raise ValueError(f"Expected at most 1 casing polyline, got {len(casing_polys)}")

    grain = Geo_ZR_Grain(solid_poly_zr=solid_polys[0], void_polys_zr=tuple(void_polys), void_circles_zr=tuple(void_circles), inhibitor_lines_zr=tuple(inhibitor_lines), inhibitor_polys_zr=tuple(inhibitor_polys))
    return MotorConfig(pro=pro, mot=mot, grain=grain, finocyls=tuple(finocyls), void_spheres_3d=tuple(void_spheres_3d), casing_poly_zr=casing_polys[0] if casing_polys else None, fid=fid)

def load_motor_dsl(path: str | Path, pro: ParaPro = ParaPro(), mot: ParaMot = ParaMot(), fid: ParaFid = ParaFid()) -> MotorConfig:
    """Load and parse an ASCII geometry DSL file into a MotorConfig."""
    return parse_motor_dsl(Path(path).read_text(encoding="utf-8"), pro=pro, mot=mot, fid=fid)
