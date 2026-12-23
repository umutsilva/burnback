from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class ReferenceData:
    label: str
    color: str
    time_s: np.ndarray
    thrust_n: np.ndarray
    pc_pa: np.ndarray

@dataclass(frozen=True)
class AreaReferenceData:
    label: str
    color: str
    web_m: np.ndarray
    area_m2: np.ndarray

def _load_cols(path: str, usecols: tuple[int, ...], skiprows: int) -> np.ndarray | None:
    try:
        raw = np.loadtxt(path, comments="#", usecols=usecols, skiprows=skiprows)
    except OSError:
        return None
    return np.atleast_2d(raw) if raw.size > 0 else None

def load_reference_data(path: str, label: str, color: str, force_scale: float = 1.0, pc_scale: float = 1e5, skiprows: int = 1, pc_align_pa: float = 0.3e6) -> ReferenceData | None:
    """Load test-stand time [s], force [N], and chamber pressure [bar -> Pa], aligned to Pc threshold."""
    raw = _load_cols(path, (0, 1, 2), skiprows)
    if raw is None:
        return None
    time_s, thrust_n, pc_pa = raw[:, 0], raw[:, 1] * force_scale, raw[:, 2] * pc_scale
    idx = np.flatnonzero(pc_pa >= pc_align_pa)
    if len(idx) > 0:
        keep = slice(int(idx[0]), None)
        time_s, thrust_n, pc_pa = time_s[keep] - time_s[idx[0]], thrust_n[keep], pc_pa[keep]
    return ReferenceData(label=label, color=color, time_s=time_s, thrust_n=thrust_n, pc_pa=pc_pa)

def load_area_reference_data(path: str, label: str, color: str, web_scale: float = 1e-3, area_scale: float = 1e-6, skiprows: int = 1) -> AreaReferenceData | None:
    """Load reference web [mm -> m] and burning area [mm^2 -> m^2] with no alignment."""
    raw = _load_cols(path, (0, 1), skiprows)
    if raw is None:
        return None
    return AreaReferenceData(label=label, color=color, web_m=raw[:, 0] * web_scale, area_m2=raw[:, 1] * area_scale)
