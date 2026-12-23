from dataclasses import dataclass

import numpy as np

from config import Phase

@dataclass(frozen=True)
class SurfaceMesh:
    verts: np.ndarray
    faces: np.ndarray

@dataclass(frozen=True)
class State_Grid:
    spacing: tuple[float, float, float]
    origin: np.ndarray
    phi_envelope: np.ndarray
    d_fixed: np.ndarray
    phi_burn_initial: np.ndarray
    sub_offsets: tuple[np.ndarray, np.ndarray, np.ndarray]
    chamber_vol_m3: float = 0.0

@dataclass
class Step:
    step_no: int = 0
    time_s: float = 0.0
    dt_s: float = 0.0
    web_m: float = 0.0
    web_rem_m: float = 0.0
    pc_pa: float = 0.0
    pc_max_pa: float = 0.0
    r_throat_m: float = 0.0
    throat_area_m2: float = 0.0
    burning_area_m2: float = 0.0
    fixed_area_m2: float = 0.0
    vol_m3: float = 0.0
    kn: float = 0.0
    rb_m_s: float = 0.0
    rt_dot_m_s: float = 0.0
    thrust_n: float = 0.0
    thrust_max_n: float = 0.0
    mdot_kg_s: float = 0.0
    m_prop_kg: float = 0.0
    total_impulse_ns: float = 0.0
    isp_s: float = 0.0
    phase: Phase = "INIT"
    burn_mesh: SurfaceMesh | None = None
    fixed_mesh: SurfaceMesh | None = None

@dataclass(frozen=True)
class SummarySteps:
    t_action_s: float = 0.0
    pc_avg_pa: float = 0.0
    thrust_avg_n: float = 0.0

@dataclass
class EventMarkers:
    time_events: tuple = ()
    pc_points:   tuple = ()
    f_points:    tuple = ()
    web_events:  tuple = ()
