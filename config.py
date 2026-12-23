from dataclasses import dataclass
from typing import Literal

Phase = Literal[
    "INIT",
    "IGNITION",
    "MAIN_BURN",
    "BLOWDOWN",
    "CUTOFF_TIME",
    "CUTOFF_STEPS",
    "CUTOFF_THRUST",
    "CUTOFF_PRESSURE",
]
TERMINAL_PHASES: tuple[Phase, ...] = (
    "CUTOFF_TIME",
    "CUTOFF_STEPS",
    "CUTOFF_THRUST",
    "CUTOFF_PRESSURE",
)

Point2D = tuple[float, float]
Poly2D  = tuple[Point2D, ...]
MultiPoly2D = tuple[Poly2D, ...]
Circle2D = tuple[float, float, float]
Sphere3D = tuple[float, float, float, float]

# --- Physical Motor Design ---
@dataclass(frozen=True)
class ParaPro:
    rho_p:  float = 1720.0        # [kg/m^3]
    c_star: float = 1595.0        # [m/s]
    burn_a: float = 5.603087e-6   # [m/s / Pa^n]
    burn_n: float = 0.49887       # [-]
    gamma:  float = 1.20          # [-] ratio of specific heats
    r_gas_j_kgk: float = 310.0    # [J/(kg·K)] combustion gas constant
    t_flame_k: float = 3100.0     # [K] flame temperature

@dataclass(frozen=True)
class ParaMot:
    throat_radius_m: float = 25.0e-3
    throat_erosion_ref_m_s: float = 0.05e-3 # radial erosion rate at reference pressure [m/s]
    throat_erosion_p_ref_pa: float = 7e6    # reference chamber pressure for erosion [Pa]
    throat_erosion_exp: float = 0.8         # pressure exponent (Bartz convective ~0.8)
    cf: float = 1.45                        # fixed thrust coefficient when use_variable_cf=False
    expansion_ratio: float = 6.0            # nozzle Ae/At [-] for variable Cf model
    cf_efficiency: float = 0.96             # nozzle efficiency factor [-] for variable Cf model
    chamber_vol_m3: float = 0.035           # fallback internal volume [m^3] when the geometry defines no casing polyline
    p_amb_pa: float = 101300.0              # ambient / initial chamber pressure [Pa]

@dataclass(frozen=True)
class Geo_ZR_Grain:
    # Closed 2D (z, r) [mm] polygon defining the base solid propellant cross-section
    solid_poly_zr: Poly2D
    # 2D (z, r) [mm] polygons subtracted from solid_poly_zr
    void_polys_zr: MultiPoly2D = ()
    # 2D (z_center, r_center, r_minor) [mm] circular voids subtracted from solid_poly_zr
    void_circles_zr: tuple[Circle2D, ...] = ()
    # 2D (z, r) [mm] polylines marking inhibited surfaces (buffered by inhibitor_eps_m)
    inhibitor_lines_zr: MultiPoly2D = ()
    # Optional 2D (z, r) [mm] polygons marking inhibited zones
    inhibitor_polys_zr: MultiPoly2D = ()

@dataclass(frozen=True)
class Geo_XY_Finocyl:
    num_fins: int
    half_width_root_mm: float
    half_width_tip_mm: float
    tip_radius_mm: float
    z_fore_mm: float
    z_aft_mm: float
    z_taper_start_mm: float
    taper_angle_deg: float
    phase_deg: float
    dir: Literal["aft", "fore"]
    r_fillet_mm: float = 0.0

# --- Fidelity & Execution Settings ---
@dataclass(frozen=True)
class ParaSolver:
    n_voxels: int = 500_000
    axial_stretch: float = 2.0
    dt_min: float = 0.01
    dt_max: float = 0.30
    dt_blowdown: float = 0.01
    dw_max_m: float = 1.0e-3
    ignition_pc_fraction: float = 0.90
    min_free_vol_m3: float = 1e-6
    time_eps_s: float = 1e-9
    substeps_ode: int = 20
    vol_sub_samples: int = 4
    cutoff_time_s:   float = 30.0
    cutoff_pc_ratio: float = 1.02
    cutoff_thrust_n: float = 100.0
    cutoff_steps:      int = 200

@dataclass(frozen=True)
class ParaPhysics:
    enable_throat_erosion: bool = True
    use_unsteady_pc_ode: bool = True
    use_variable_cf: bool = True

@dataclass(frozen=True)
class ParaFid:
    solver: ParaSolver = ParaSolver()
    physics: ParaPhysics = ParaPhysics()
    # Geometric & SDF numerical tolerances
    sdf_2d_oversample: int = 4
    sdf_2d_min_pts: int = 100
    inhibitor_eps_m: float = 0.25e-3
    envelope_offset_m: float = 1e-6
    empty_geom_dist_m: float = 1e3
    wall_skin_tol_factor: float = 0.20
    envelope_margin_factor: float = 0.25
    fixed_tol_factor: float = 0.50

@dataclass(frozen=True)
class MotorConfig:
    grain: Geo_ZR_Grain
    pro: ParaPro = ParaPro()
    mot: ParaMot = ParaMot()
    finocyls: tuple[Geo_XY_Finocyl, ...] = ()
    void_spheres_3d: tuple[Sphere3D, ...] = ()
    # Closed 2D (z, r) [mm] gas-side casing contour; revolved volume is the total motor volume and its wall inhibits burning
    casing_poly_zr: Poly2D | None = None
    fid: ParaFid = ParaFid()
