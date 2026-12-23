from dataclasses import dataclass, fields
from pathlib import Path
import re

from config import MotorConfig, ParaFid, ParaMot, ParaPhysics, ParaPro, ParaSolver
from dsl import parse_motor_dsl

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
SOLVER_INT_KEYS = frozenset({"n_voxels", "substeps_ode", "vol_sub_samples", "cutoff_steps"})
FIDELITY_INT_KEYS = frozenset({"sdf_2d_oversample", "sdf_2d_min_pts"})

@dataclass(frozen=True)
class LoadedDesign:
    name: str
    geometry_id: str
    cfg: MotorConfig
    sources: tuple[tuple[str, str], ...]

def discover_designs(folder: Path) -> list[str]:
    """Return sorted design ids from design.<id>.txt files in folder."""
    names = []
    for path in sorted(folder.glob("design.*.txt")):
        name = path.name[len("design."):-len(".txt")]
        if not ID_PATTERN.fullmatch(name):
            raise ValueError(f"Invalid design filename {path.name!r}: id must match {ID_PATTERN.pattern}")
        names.append(name)
    return names

def _parse_kv(text: str, source: str) -> dict[str, tuple[str, int]]:
    kv: dict[str, tuple[str, int]] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"{source}:{line_no}: expected 'key = value', got {line!r}")
        key, val = (part.strip() for part in line.split("=", 1))
        if not key or not val:
            raise ValueError(f"{source}:{line_no}: empty key or value in {line!r}")
        if key in kv:
            raise ValueError(f"{source}:{line_no}: duplicate key {key!r}")
        kv[key] = (val, line_no)
    return kv

def _check_keys(kv: dict[str, tuple[str, int]], expected: list[str] | frozenset[str], source: str) -> None:
    expected_set = set(expected)
    unknown = sorted((line_no, key) for key, (_, line_no) in kv.items() if key not in expected_set)
    if unknown:
        line_no, key = unknown[0]
        raise ValueError(f"{source}:{line_no}: unknown key {key!r}")
    missing = sorted(expected_set - kv.keys())
    if missing:
        raise ValueError(f"{source}: missing required key(s): {', '.join(missing)}")

def _parse_float(raw: str, source: str, line_no: int, key: str) -> float:
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{source}:{line_no}: invalid float for {key}: {raw!r}") from None

def _parse_int(raw: str, source: str, line_no: int, key: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{source}:{line_no}: invalid integer for {key}: {raw!r}") from None

def _parse_bool(raw: str, source: str, line_no: int, key: str) -> bool:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise ValueError(f"{source}:{line_no}: invalid boolean for {key}: {raw!r} (expected true/false)")

def parse_propellant(text: str, source: str) -> ParaPro:
    kv = _parse_kv(text, source)
    expected = [f.name for f in fields(ParaPro)]
    _check_keys(kv, expected, source)
    values = {name: _parse_float(kv[name][0], source, kv[name][1], name) for name in expected}
    return ParaPro(**values)

def parse_motor(text: str, source: str) -> ParaMot:
    kv = _parse_kv(text, source)
    expected = [f.name for f in fields(ParaMot)]
    _check_keys(kv, expected, source)
    values = {name: _parse_float(kv[name][0], source, kv[name][1], name) for name in expected}
    return ParaMot(**values)

def parse_solver(text: str, source: str) -> ParaFid:
    expected_sections = ("solver", "physics", "fidelity")
    sections: dict[str, dict[str, tuple[str, int]]] = {}
    current = None
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            if name not in expected_sections:
                raise ValueError(f"{source}:{line_no}: unknown section [{name}]")
            if name in sections:
                raise ValueError(f"{source}:{line_no}: duplicate section [{name}]")
            sections[name] = {}
            current = name
            continue
        if current is None:
            raise ValueError(f"{source}:{line_no}: key outside any section")
        if "=" not in line:
            raise ValueError(f"{source}:{line_no}: expected 'key = value', got {line!r}")
        key, val = (part.strip() for part in line.split("=", 1))
        if not key or not val:
            raise ValueError(f"{source}:{line_no}: empty key or value in {line!r}")
        if key in sections[current]:
            raise ValueError(f"{source}:{line_no}: duplicate key {key!r} in [{current}]")
        sections[current][key] = (val, line_no)

    missing_sections = [name for name in expected_sections if name not in sections]
    if missing_sections:
        raise ValueError(f"{source}: missing required section(s): {', '.join(missing_sections)}")

    solver_fields = [f.name for f in fields(ParaSolver)]
    physics_fields = [f.name for f in fields(ParaPhysics)]
    fidelity_fields = [f.name for f in fields(ParaFid) if f.name not in ("solver", "physics")]
    _check_keys(sections["solver"], solver_fields, source)
    _check_keys(sections["physics"], physics_fields, source)
    _check_keys(sections["fidelity"], fidelity_fields, source)

    solver_values = {}
    for name in solver_fields:
        raw, line_no = sections["solver"][name]
        solver_values[name] = _parse_int(raw, source, line_no, name) if name in SOLVER_INT_KEYS else _parse_float(raw, source, line_no, name)
    physics_values = {name: _parse_bool(sections["physics"][name][0], source, sections["physics"][name][1], name) for name in physics_fields}
    fidelity_values = {}
    for name in fidelity_fields:
        raw, line_no = sections["fidelity"][name]
        fidelity_values[name] = _parse_int(raw, source, line_no, name) if name in FIDELITY_INT_KEYS else _parse_float(raw, source, line_no, name)
    return ParaFid(solver=ParaSolver(**solver_values), physics=ParaPhysics(**physics_values), **fidelity_values)

def parse_design(text: str, source: str) -> dict[str, str]:
    kv = _parse_kv(text, source)
    expected = ("geometry", "motor", "propellant", "solver")
    _check_keys(kv, expected, source)
    refs = {}
    for role in expected:
        val, line_no = kv[role]
        if not ID_PATTERN.fullmatch(val):
            raise ValueError(f"{source}:{line_no}: invalid {role} id {val!r}")
        refs[role] = val
    return refs

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"Cannot read {path}: {exc}") from None

def load_design(folder: Path, design: str) -> LoadedDesign:
    """Strictly load design file and its referenced geometry/motor/propellant/solver files."""
    if not ID_PATTERN.fullmatch(design):
        raise ValueError(f"Invalid design id {design!r}")
    design_path = folder / f"design.{design}.txt"
    design_text = _read_text(design_path)
    refs = parse_design(design_text, design_path.name)

    geometry_path = folder / f"geometry.{refs['geometry']}.txt"
    motor_path = folder / f"motor.{refs['motor']}.txt"
    propellant_path = folder / f"propellant.{refs['propellant']}.txt"
    solver_path = folder / f"solver.{refs['solver']}.txt"
    geometry_text = _read_text(geometry_path)
    motor_text = _read_text(motor_path)
    propellant_text = _read_text(propellant_path)
    solver_text = _read_text(solver_path)

    pro = parse_propellant(propellant_text, propellant_path.name)
    mot = parse_motor(motor_text, motor_path.name)
    fid = parse_solver(solver_text, solver_path.name)
    cfg = parse_motor_dsl(geometry_text, pro=pro, mot=mot, fid=fid)
    sources = ((design_path.name, design_text), (geometry_path.name, geometry_text), (motor_path.name, motor_text), (propellant_path.name, propellant_text), (solver_path.name, solver_text))
    return LoadedDesign(name=design, geometry_id=refs["geometry"], cfg=cfg, sources=sources)
