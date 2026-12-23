import numpy as np
import shapely
import skfmm
from scipy.interpolate import interpn
from scipy.ndimage import map_coordinates
from shapely.geometry import Point, Polygon
from skimage.measure import marching_cubes

from config import Geo_XY_Finocyl, MotorConfig
from state import State_Grid, Step, SurfaceMesh

def initialize_2d_profiles(cfg: MotorConfig):
    """Build physical 2D grain polygon (clipped to the casing), burning boundary, and inhibited boundary in [m]."""
    mm_to_m = 1e-3
    grain_phys = Polygon([(z * mm_to_m, r * mm_to_m) for z, r in cfg.grain.solid_poly_zr]).buffer(0)
    casing_phys = Polygon([(z * mm_to_m, r * mm_to_m) for z, r in cfg.casing_poly_zr]).buffer(0) if cfg.casing_poly_zr is not None else None

    voids = [Polygon([(z * mm_to_m, r * mm_to_m) for z, r in poly_pts]).buffer(0) for poly_pts in cfg.grain.void_polys_zr]
    voids.extend(Point(z_c * mm_to_m, r_c * mm_to_m).buffer(r_m * mm_to_m, quad_segs=32) for z_c, r_c, r_m in cfg.grain.void_circles_zr)
    if voids:
        grain_phys = grain_phys.difference(shapely.union_all(voids))
    if casing_phys is not None:
        grain_phys = grain_phys.intersection(casing_phys)

    masks = [shapely.LineString([(z * mm_to_m, r * mm_to_m) for z, r in line_pts]).buffer(cfg.fid.inhibitor_eps_m) for line_pts in cfg.grain.inhibitor_lines_zr]
    masks.extend(Polygon([(z * mm_to_m, r * mm_to_m) for z, r in poly_pts]).buffer(0) for poly_pts in cfg.grain.inhibitor_polys_zr)
    if casing_phys is not None:
        masks.append(casing_phys.boundary.buffer(cfg.fid.inhibitor_eps_m))

    boundary = grain_phys.boundary
    if masks:
        fixed_geom = boundary.intersection(shapely.union_all(masks))
        burn_geom = boundary.difference(fixed_geom)
    else:
        fixed_geom = shapely.GeometryCollection()
        burn_geom = boundary

    return grain_phys, burn_geom, fixed_geom

def casing_volume_m3(cfg: MotorConfig) -> float:
    """Total internal motor volume [m^3] from the gas-side casing contour, or the motor fallback volume."""
    if cfg.casing_poly_zr is None:
        return cfg.mot.chamber_vol_m3
    poly = Polygon([(z * 1e-3, r * 1e-3) for z, r in cfg.casing_poly_zr]).buffer(0)
    if poly.is_empty or poly.bounds[1] < 0.0 or poly.centroid.y <= 0.0:
        raise ValueError("casing polyline must enclose a positive-volume region with r >= 0")
    return float(2.0 * np.pi * poly.area * poly.centroid.y)

def initialize_finocyl_sdf(fin: Geo_XY_Finocyl, Z: np.ndarray, rad: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Signed distance field for 3D tapered finocyl slots in [m] (negative inside void)."""
    mm_to_m = 1e-3
    half_width_root_m = fin.half_width_root_mm * mm_to_m
    half_width_tip_m = fin.half_width_tip_mm * mm_to_m
    tip_radius_m = fin.tip_radius_mm * mm_to_m
    z_fore_m = fin.z_fore_mm * mm_to_m
    z_aft_m = fin.z_aft_mm * mm_to_m
    z_taper_start_m = fin.z_taper_start_mm * mm_to_m
    r_fillet_m = fin.r_fillet_mm * mm_to_m

    sector = 2.0 * np.pi / fin.num_fins
    theta_rot = theta - np.deg2rad(fin.phase_deg)
    alpha_sym = (theta_rot + 0.5 * sector) % sector - 0.5 * sector
    y_rot = rad * np.cos(alpha_sym)
    x_rot = np.abs(rad * np.sin(alpha_sym))

    dx_w = half_width_tip_m - half_width_root_m
    dy_w = tip_radius_m
    tan_a = np.tan(np.deg2rad(fin.taper_angle_deg))

    d_side = ((x_rot - half_width_root_m) * dy_w - y_rot * dx_w) / np.hypot(dx_w, dy_w) + r_fillet_m
    d_tip_flat = (y_rot - tip_radius_m) + r_fillet_m
    z_ramp = (z_taper_start_m - Z) if fin.dir == "aft" else (Z - z_taper_start_m)
    d_tip_ramp = ((y_rot - tip_radius_m) + tan_a * z_ramp) / np.hypot(1.0, tan_a) + r_fillet_m
    d_fore = (z_fore_m - Z) + r_fillet_m
    d_aft = (Z - z_aft_m) + r_fillet_m

    distances = [d_side, d_tip_flat, d_tip_ramp, d_fore, d_aft]
    dist_out = np.sqrt(np.sum(np.square([np.maximum(d, 0.0) for d in distances]), axis=0))
    dist_in = np.minimum(0.0, np.maximum.reduce(distances, axis=0))
    return dist_out + dist_in - r_fillet_m

def build_state_grid(cfg: MotorConfig) -> State_Grid:
    """Derive domain bounds from grain geometry, size grid from n_voxels & axial_stretch, and build 3D SDFs in [m]."""
    mm_to_m = 1e-3
    poly, burn_geom, fixed_geom = initialize_2d_profiles(cfg)
    z_min_g, _, z_max_g, r_max_g = poly.bounds

    lx = 2.0 * r_max_g
    ly = 2.0 * r_max_g
    lz = z_max_g - z_min_g

    h_xy = ((lx * ly * lz) / (cfg.fid.solver.n_voxels * cfg.fid.solver.axial_stretch)) ** (1.0 / 3.0)
    h_z = h_xy * cfg.fid.solver.axial_stretch

    nx = max(4, round(lx / h_xy) + 1)
    ny = max(4, round(ly / h_xy) + 1)
    nz = max(4, round(lz / h_z) + 1)

    dx = lx / (nx - 1)
    dy = ly / (ny - 1)
    dz = lz / (nz - 1)
    spacing = (dx, dy, dz)

    x = np.linspace(-r_max_g - dx, r_max_g + dx, nx + 2)
    y = np.linspace(-r_max_g - dy, r_max_g + dy, ny + 2)
    z = np.linspace(z_min_g - dz, z_max_g + dz, nz + 2)

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    rad = np.hypot(X, Y)
    theta = np.arctan2(Y, X)

    r_corner = np.max(rad)
    nz_2d = max(cfg.fid.sdf_2d_min_pts, round((z[-1] - z[0]) / (dz / cfg.fid.sdf_2d_oversample)) + 1)
    nr_2d = max(cfg.fid.sdf_2d_min_pts, round(r_corner / (min(dx, dy) / cfg.fid.sdf_2d_oversample)) + 1)
    z_1d = np.linspace(z[0], z[-1], nz_2d)
    r_1d = np.linspace(0.0, r_corner, nr_2d)

    Zg, Rg = np.meshgrid(z_1d, r_1d, indexing="ij")
    pts_2d = shapely.points(Zg.ravel(), Rg.ravel())

    sign_2d = np.where(shapely.contains_xy(poly, Zg, Rg), 1.0, -1.0)
    d_all_2d = shapely.distance(pts_2d, poly.boundary).reshape(Zg.shape)
    d_burn_2d = shapely.distance(pts_2d, burn_geom).reshape(Zg.shape) if not burn_geom.is_empty else np.full(Zg.shape, cfg.fid.empty_geom_dist_m)
    d_fixed_2d = shapely.distance(pts_2d, fixed_geom).reshape(Zg.shape) if not fixed_geom.is_empty else np.full(Zg.shape, cfg.fid.empty_geom_dist_m)

    phi_env_2d = sign_2d * d_all_2d - cfg.fid.envelope_offset_m
    in_void_2d = (sign_2d < 0.0) & (d_burn_2d <= d_fixed_2d)
    phi_burn_2d = np.where(in_void_2d, -d_burn_2d, d_burn_2d)

    query_zr = np.column_stack((Z.ravel(), rad.ravel()))
    phi_envelope = interpn((z_1d, r_1d), phi_env_2d, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)
    d_fixed = interpn((z_1d, r_1d), d_fixed_2d, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)
    phi_burn_initial = interpn((z_1d, r_1d), phi_burn_2d, query_zr, bounds_error=False, fill_value=None).reshape(Z.shape)

    for fin in cfg.finocyls:
        phi_fin = initialize_finocyl_sdf(fin, Z, rad, theta)
        r_fil = fin.r_fillet_mm * mm_to_m
        if r_fil > 0.0:
            h_blend = np.maximum(r_fil - np.abs(phi_burn_initial - phi_fin), 0.0) / r_fil
            phi_burn_initial = np.minimum(phi_burn_initial, phi_fin) - 0.25 * r_fil * h_blend * h_blend
        else:
            phi_burn_initial = np.minimum(phi_burn_initial, phi_fin)

    for z_c, x_c, y_c, r_s in cfg.void_spheres_3d:
        phi_burn_initial = np.minimum(phi_burn_initial, np.hypot(Z - z_c * mm_to_m, np.hypot(X - x_c * mm_to_m, Y - y_c * mm_to_m)) - r_s * mm_to_m)

    # Re-initialize full signed distance across zero-crossing to avoid a C0 stitch seam
    masked_phi = np.ma.MaskedArray(phi_burn_initial, mask=(phi_envelope < -2.0 * max(spacing)))
    phi_fmm = np.asarray(skfmm.distance(masked_phi, dx=spacing, order=2).filled(cfg.fid.empty_geom_dist_m))
    h_max = max(spacing)
    blend = np.clip((phi_burn_initial + h_max) / (2.0 * h_max), 0.0, 1.0)
    phi_burn_initial = (1.0 - blend) * phi_burn_initial + blend * phi_fmm

    n_sub = cfg.fid.solver.vol_sub_samples
    sub_1d = (np.arange(n_sub) + 0.5) / n_sub
    sx, sy, sz = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing="ij")

    return State_Grid(
        spacing=spacing,
        origin=np.array([x[0], y[0], z[0]]),
        phi_envelope=phi_envelope,
        d_fixed=d_fixed,
        phi_burn_initial=phi_burn_initial,
        sub_offsets=(sx.ravel(), sy.ravel(), sz.ravel()),
        chamber_vol_m3=casing_volume_m3(cfg),
    )

def extract_surface(cfg: MotorConfig, grid: State_Grid, step: Step, build_meshes: bool = True) -> None:
    """Populate geometry, surface areas, solid volume, meshes, and burnout transition directly on step."""
    phi = np.minimum(grid.phi_envelope, grid.phi_burn_initial - step.web_m)
    step.web_rem_m = float(np.max(phi))
    if np.min(phi) >= 0.0 or step.web_rem_m <= 0.0:
        step.phase = "BLOWDOWN"
        step.burning_area_m2 = 0.0
        step.vol_m3 = 0.0
        return

    verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=grid.spacing)
    verts += grid.origin

    # Classify at vertices first, then take majority per triangle for cleaner surface boundaries
    vert_coords = ((verts - grid.origin) / np.asarray(grid.spacing)).T
    v_env = map_coordinates(grid.phi_envelope, vert_coords, order=1, mode="nearest")
    v_burn = map_coordinates(grid.phi_burn_initial, vert_coords, order=1, mode="nearest") - step.web_m
    v_dfix = map_coordinates(grid.d_fixed, vert_coords, order=1, mode="nearest")

    h_min, h_max = min(grid.spacing), max(grid.spacing)
    vert_fixed = (v_dfix < cfg.fid.wall_skin_tol_factor * h_min) | ((v_env <= v_burn + cfg.fid.envelope_margin_factor * h_min) & (v_dfix < cfg.fid.fixed_tol_factor * h_max))
    fixed_mask = np.sum(vert_fixed[faces], axis=1) >= 2
    burning_mask = ~fixed_mask

    p1, p2, p3 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)

    # Sub-cell trilinear quadrature on boundary cells for accurate solid volume (phi > 0)
    dv = grid.spacing[0] * grid.spacing[1] * grid.spacing[2]
    h_diag = np.hypot(np.hypot(grid.spacing[0], grid.spacing[1]), grid.spacing[2])
    c000 = phi[:-1, :-1, :-1]
    c100 = phi[1:, :-1, :-1]
    c010 = phi[:-1, 1:, :-1]
    c110 = phi[1:, 1:, :-1]
    c001 = phi[:-1, :-1, 1:]
    c101 = phi[1:, :-1, 1:]
    c011 = phi[:-1, 1:, 1:]
    c111 = phi[1:, 1:, 1:]

    interior_count = np.count_nonzero(c000 > h_diag)
    c_max = np.maximum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
    boundary_mask = (c000 <= h_diag) & (c_max > 0.0)

    if np.any(boundary_mask):
        n_sub = cfg.fid.solver.vol_sub_samples
        sub_1d = (np.arange(n_sub) + 0.5) / n_sub
        sx, sy, sz = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing="ij")
        sx, sy, sz = sx.ravel(), sy.ravel(), sz.ravel()

        c00 = c000[boundary_mask][:, None] * (1.0 - sx) + c100[boundary_mask][:, None] * sx
        c10 = c010[boundary_mask][:, None] * (1.0 - sx) + c110[boundary_mask][:, None] * sx
        c01 = c001[boundary_mask][:, None] * (1.0 - sx) + c101[boundary_mask][:, None] * sx
        c11 = c011[boundary_mask][:, None] * (1.0 - sx) + c111[boundary_mask][:, None] * sx
        phi_sub = (c00 * (1.0 - sy) + c10 * sy) * (1.0 - sz) + (c01 * (1.0 - sy) + c11 * sy) * sz
        step.vol_m3 = (interior_count + np.sum(phi_sub > 0.0) / (n_sub ** 3)) * dv
    else:
        step.vol_m3 = interior_count * dv

    raw_burn_area = float(np.sum(tri_areas * burning_mask))
    step.fixed_area_m2 = float(np.sum(tri_areas * fixed_mask))
    if raw_burn_area <= 0.0:
        step.phase = "BLOWDOWN"
        step.burning_area_m2 = 0.0
    else:
        step.burning_area_m2 = raw_burn_area

    if build_meshes:
        burn_faces = faces[burning_mask]
        fixed_faces = faces[fixed_mask]
        if step.phase != "BLOWDOWN" and len(burn_faces) > 0:
            step.burn_mesh = SurfaceMesh(verts=verts, faces=burn_faces)
        if len(fixed_faces) > 0:
            step.fixed_mesh = SurfaceMesh(verts=verts, faces=fixed_faces)
