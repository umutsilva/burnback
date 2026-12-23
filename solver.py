from collections.abc import Callable

import numpy as np

from ballistics import burn_rate_m_s, estimate_eq_pressure_pa, integrate_chamber_pressure, mdot_kg_s, throat_erosion_rate_m_s, thrust_coeff
from config import TERMINAL_PHASES, MotorConfig, Phase
from geometry import extract_surface
from state import EventMarkers, State_Grid, Step, SummarySteps

def update_step_rates(cfg: MotorConfig, step: Step, prev: Step | None = None, m_prop_0_kg: float = 0.0) -> None:
    """Populate instantaneous ballistic rates, running aggregates, and phase transitions in place on step."""
    is_burning = step.phase != "BLOWDOWN"
    step.thrust_n = thrust_coeff(cfg, step.pc_pa) * step.pc_pa * step.throat_area_m2
    step.rb_m_s = burn_rate_m_s(cfg, step.pc_pa) if is_burning else 0.0
    step.rt_dot_m_s = throat_erosion_rate_m_s(cfg, step.pc_pa) if is_burning else 0.0
    step.mdot_kg_s = mdot_kg_s(cfg, step.pc_pa, step.throat_area_m2)
    step.m_prop_kg = cfg.pro.rho_p * step.vol_m3

    if prev is None:
        step.pc_max_pa = step.pc_pa
        step.thrust_max_n = step.thrust_n
    else:
        step.total_impulse_ns = prev.total_impulse_ns + 0.5 * (prev.thrust_n + step.thrust_n) * step.dt_s
        step.pc_max_pa = max(prev.pc_max_pa, step.pc_pa)
        step.thrust_max_n = max(prev.thrust_max_n, step.thrust_n)
        m_consumed_kg = (m_prop_0_kg - step.m_prop_kg) if m_prop_0_kg > 0.0 else 0.0
        step.isp_s = (step.total_impulse_ns / (m_consumed_kg * 9.80665)) if m_consumed_kg > 1e-9 else 0.0

    if step.phase == "IGNITION" and step.pc_pa >= cfg.fid.solver.ignition_pc_fraction * estimate_eq_pressure_pa(cfg, step.kn):
        step.phase = "MAIN_BURN"

    if step.step_no >= cfg.fid.solver.cutoff_steps:
        step.phase = "CUTOFF_STEPS"
    elif step.time_s >= cfg.fid.solver.cutoff_time_s - cfg.fid.solver.time_eps_s:
        step.phase = "CUTOFF_TIME"
    elif step.phase == "BLOWDOWN":
        if step.thrust_n <= cfg.fid.solver.cutoff_thrust_n:
            step.phase = "CUTOFF_THRUST"
        elif step.pc_pa <= cfg.mot.p_amb_pa * cfg.fid.solver.cutoff_pc_ratio:
            step.phase = "CUTOFF_PRESSURE"

def initialize_step(cfg: MotorConfig, grid: State_Grid, build_meshes: bool = True) -> Step:
    """Create and populate the t = 0 INIT step directly."""
    step = Step(step_no=0, phase="INIT")
    extract_surface(cfg, grid, step, build_meshes=build_meshes)

    step.r_throat_m = cfg.mot.throat_radius_m
    step.throat_area_m2 = np.pi * (step.r_throat_m ** 2)
    step.kn = (step.burning_area_m2 / step.throat_area_m2) if step.throat_area_m2 > 0.0 else 0.0

    v_free_m3 = max(grid.chamber_vol_m3 - step.vol_m3, cfg.fid.solver.min_free_vol_m3)
    step.pc_pa = integrate_chamber_pressure(cfg, cfg.mot.p_amb_pa, 0.0, step.burning_area_m2, step.burning_area_m2, v_free_m3, v_free_m3, step.throat_area_m2, step.throat_area_m2)
    update_step_rates(cfg, step)
    return step

def calculate_next_step(cfg: MotorConfig, grid: State_Grid, prev: Step, m_prop_0_kg: float, build_meshes: bool = True) -> Step:
    """Create a Step, populate state chronologically based on active phase, and assign next phase."""
    active_phase: Phase = "IGNITION" if prev.phase == "INIT" else prev.phase
    step = Step(step_no=prev.step_no + 1, phase=active_phase)

    # 1. Step size dt selection by active phase
    if active_phase == "IGNITION":
        dt = cfg.fid.solver.dt_min
    elif active_phase == "MAIN_BURN":
        pc_eq = estimate_eq_pressure_pa(cfg, prev.kn)
        rb_bound = max(prev.rb_m_s, burn_rate_m_s(cfg, pc_eq))
        dt = float(np.clip(cfg.fid.solver.dw_max_m / rb_bound, cfg.fid.solver.dt_min, cfg.fid.solver.dt_max)) if rb_bound > 0.0 else cfg.fid.solver.dt_min
    else:  # BLOWDOWN
        dt = cfg.fid.solver.dt_blowdown

    if active_phase in ("IGNITION", "MAIN_BURN") and prev.rb_m_s > 0.0 and prev.web_rem_m <= prev.rb_m_s * dt:
        dt = prev.web_rem_m / prev.rb_m_s
    step.dt_s = dt
    step.time_s = prev.time_s + step.dt_s

    # 2. Web advance & 3D geometry extraction
    if active_phase == "BLOWDOWN":
        step.web_m, step.vol_m3, step.fixed_area_m2, step.web_rem_m, step.fixed_mesh = prev.web_m, prev.vol_m3, prev.fixed_area_m2, prev.web_rem_m, prev.fixed_mesh
    elif prev.rb_m_s > 0.0 and prev.web_rem_m <= prev.rb_m_s * step.dt_s + 1e-15:
        step.phase = "BLOWDOWN"
        step.web_m = prev.web_m + prev.web_rem_m
        step.fixed_area_m2, step.fixed_mesh = prev.fixed_area_m2, prev.fixed_mesh
    else:
        step.web_m = prev.web_m + prev.rb_m_s * step.dt_s
        extract_surface(cfg, grid, step, build_meshes=build_meshes)

    # 3. Throat erosion & chamber pressure integration
    step.r_throat_m = prev.r_throat_m + prev.rt_dot_m_s * step.dt_s
    step.throat_area_m2 = np.pi * (step.r_throat_m ** 2)
    step.kn = (step.burning_area_m2 / step.throat_area_m2) if step.throat_area_m2 > 0.0 else 0.0

    v_free_0_m3 = max(grid.chamber_vol_m3 - prev.vol_m3, cfg.fid.solver.min_free_vol_m3)
    v_free_1_m3 = max(grid.chamber_vol_m3 - step.vol_m3, cfg.fid.solver.min_free_vol_m3)
    step.pc_pa = integrate_chamber_pressure(cfg, prev.pc_pa, step.dt_s, prev.burning_area_m2, step.burning_area_m2, v_free_0_m3, v_free_1_m3, prev.throat_area_m2, step.throat_area_m2)

    # 4. Instantaneous rates, mass, aggregates & phase transitions
    update_step_rates(cfg, step, prev, m_prop_0_kg)
    return step

def solve_burnback(cfg: MotorConfig, grid: State_Grid, t0: float, on_step: Callable[[list[Step], float], None] | None = None, build_meshes: bool = True) -> list[Step]:
    """Step through time t = 0..t_end coupling 3D burnback, unsteady Pc, and Pc-coupled throat erosion."""
    steps = [initialize_step(cfg, grid, build_meshes=build_meshes)]
    if on_step is not None:
        on_step(steps, t0)

    while steps[-1].phase not in TERMINAL_PHASES:
        steps.append(calculate_next_step(cfg, grid, steps[-1], steps[0].m_prop_kg, build_meshes=build_meshes))
        if on_step is not None:
            on_step(steps, t0)

    return steps

def summarize_steps(steps: list[Step]) -> SummarySteps:
    """Compute post-simulation action time (10% peak thrust threshold) and action-time averages."""
    if len(steps) < 2:
        return SummarySteps(t_action_s=0.0, pc_avg_pa=steps[0].pc_pa if steps else 0.0, thrust_avg_n=steps[0].thrust_n if steps else 0.0)

    times = np.array([s.time_s for s in steps])
    pcs = np.array([s.pc_pa for s in steps])
    thrusts = np.array([s.thrust_n for s in steps])

    f_thresh = 0.10 * steps[-1].thrust_max_n
    active_idx = np.flatnonzero(thrusts >= f_thresh)
    if len(active_idx) < 2 or f_thresh <= 0.0:
        t_action = float(times[-1] - times[0])
        if t_action <= 0.0:
            return SummarySteps(t_action_s=0.0, pc_avg_pa=float(pcs[-1]), thrust_avg_n=float(thrusts[-1]))
        return SummarySteps(t_action_s=t_action, pc_avg_pa=float(np.trapz(pcs, times) / t_action), thrust_avg_n=float(np.trapz(thrusts, times) / t_action))

    i0, i1 = int(active_idx[0]), int(active_idx[-1])
    t_start = times[i0 - 1] + (f_thresh - thrusts[i0 - 1]) / (thrusts[i0] - thrusts[i0 - 1]) * (times[i0] - times[i0 - 1]) if i0 > 0 and thrusts[i0] > thrusts[i0 - 1] else times[i0]
    t_end = times[i1] + (thrusts[i1] - f_thresh) / (thrusts[i1] - thrusts[i1 + 1]) * (times[i1 + 1] - times[i1]) if i1 < len(steps) - 1 and thrusts[i1] > thrusts[i1 + 1] else times[i1]

    t_action = float(t_end - t_start)
    if t_action <= 0.0:
        return SummarySteps(t_action_s=0.0, pc_avg_pa=float(pcs[i0]), thrust_avg_n=float(thrusts[i0]))

    mask_mid = (times > t_start) & (times < t_end)
    t_win = np.concatenate(([t_start], times[mask_mid], [t_end]))
    pc_win = np.concatenate(([float(np.interp(t_start, times, pcs))], pcs[mask_mid], [float(np.interp(t_end, times, pcs))]))
    f_win = np.concatenate(([f_thresh], thrusts[mask_mid], [f_thresh]))
    return SummarySteps(t_action_s=t_action, pc_avg_pa=float(np.trapz(pc_win, t_win) / t_action), thrust_avg_n=float(np.trapz(f_win, t_win) / t_action))

def compute_event_markers(steps: list[Step]) -> EventMarkers:
    """Identify key ballistic and geometric transition markers (SI values)."""
    markers = EventMarkers()
    if not steps:
        return markers

    times = np.array([s.time_s for s in steps])
    pcs_pa = np.array([s.pc_pa for s in steps])
    thrusts_n = np.array([s.thrust_n for s in steps])
    webs_m = np.array([s.web_m for s in steps])
    fixed_areas_m2 = np.array([s.fixed_area_m2 for s in steps])

    idx_meop, idx_fmax = int(np.argmax(pcs_pa)), int(np.argmax(thrusts_n))
    markers.pc_points = ((times[idx_meop], pcs_pa[idx_meop], f"MEOP ({pcs_pa[idx_meop] * 1e-6:.2f} MPa)", "dimgray"),)
    markers.f_points = ((times[idx_fmax], thrusts_n[idx_fmax], f"F_max ({thrusts_n[idx_fmax] * 1e-3:.2f} kN)", "dimgray"),)

    burnout_t = next((s.time_s for s in steps if s.phase == "BLOWDOWN"), None)
    markers.time_events = ((burnout_t, f"Burnout ({burnout_t:.2f} s)", "gray"),) if burnout_t is not None else ()

    if len(fixed_areas_m2) > 1:
        sliver_mask = fixed_areas_m2 > fixed_areas_m2.item(0) * 1.05 + 10e-6
        if np.any(sliver_mask):
            w_sliver = webs_m[int(np.argmax(sliver_mask))]
            markers.web_events = ((w_sliver, f"Wall Contact / Sliver ({w_sliver * 1e3:.1f} mm)", "purple"),)

    return markers
