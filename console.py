import time

import numpy as np

from state import State_Grid, Step, SummarySteps

def log_console_grid_ready(dt_init: float, grid: State_Grid) -> None:
    dx, dy, dz = grid.spacing
    nx, ny, nz = grid.phi_burn_initial.shape
    print(f"\n[GRID] {nx} x {ny} x {nz} = {nx*ny*nz} voxels (dx={dx * 1e3:.2f}, dy={dy * 1e3:.2f}, dz={dz * 1e3:.2f} mm) | V_motor = {grid.chamber_vol_m3 * 1e3:.3f} L initialized in {dt_init:.2f} s\n")

def log_console_step(steps: list[Step], t0: float) -> None:
    step = steps[-1]
    header1 = f"{'No':>4} {'Elap':>6} {'t':>6} {'dt':>6} {'w':>6} {'Rt':>6} {'Pc':>7} {'F':>6} {'m_prop':>7} {'Ab':>7} {'PHASE':<15}"
    header2 = f"{'[-]':>4} {'[s]':>6} {'[s]':>6} {'[s]':>6} {'[mm]':>6} {'[mm]':>6} {'[bar]':>7} {'[kN]':>6} {'[kg]':>7} {'[cm2]':>7} {'[-]':<15}"
    row = f"{step.step_no:4d} {time.perf_counter() - t0:6.3f} {step.time_s:6.3f} {step.dt_s:6.3f} {step.web_m * 1e3:6.2f} {step.r_throat_m * 1e3:6.2f} {step.pc_pa * 1e-5:7.2f} {step.thrust_n * 1e-3:6.2f} {step.m_prop_kg:7.3f} {step.burning_area_m2 * 1e4:7.1f} {step.phase:<15}"

    if step.step_no == 0:
        print(f"{header1}\n{header2}\n{row}\n{header2}\n{header1}", flush=True)
    else:
        print(f"\033[2F\033[K{row}\n\033[K{header2}\n\033[K{header1}", flush=True)

def log_console_step_summary(steps: list[Step], summary: SummarySteps) -> None:
    if not steps:
        return
    last = steps[-1]
    dm_sdf = steps[0].m_prop_kg - last.m_prop_kg
    rho_p = (steps[0].m_prop_kg / steps[0].vol_m3) if steps[0].vol_m3 > 0.0 else 0.0
    webs = np.array([s.web_m for s in steps])
    areas = np.array([s.burning_area_m2 for s in steps])
    dm_area = float(rho_p * np.trapz(areas, webs))
    m_err_pct = (100.0 * (dm_area - dm_sdf) / dm_sdf) if dm_sdf > 0.0 else 0.0
    print(f"\n[SUMMARY] t_action = {summary.t_action_s:.3f} s | Pc_max = {last.pc_max_pa * 1e-5:.2f} bar | Pc_avg = {summary.pc_avg_pa * 1e-5:.2f} bar | F_max = {last.thrust_max_n * 1e-3:.2f} kN | F_avg = {summary.thrust_avg_n * 1e-3:.2f} kN | Itot = {last.total_impulse_ns * 1e-3:.2f} kN·s | Isp = {last.isp_s:.1f} s | dm_err = {m_err_pct:+.2f}%\n", flush=True)
