import math

from config import MotorConfig

def burn_rate_m_s(cfg: MotorConfig, pc_pa: float) -> float:
    return cfg.pro.burn_a * (pc_pa ** cfg.pro.burn_n) if pc_pa >= cfg.mot.p_amb_pa else 0.0

def mdot_kg_s(cfg: MotorConfig, pc_pa: float, at_m2: float) -> float:
    if pc_pa <= cfg.mot.p_amb_pa or at_m2 <= 0.0:
        return 0.0
    g = cfg.pro.gamma
    p_crit = cfg.mot.p_amb_pa * ((0.5 * (g + 1.0)) ** (g / (g - 1.0)))
    if pc_pa >= p_crit:
        return (pc_pa * at_m2) / cfg.pro.c_star
    pr = cfg.mot.p_amb_pa / pc_pa
    rt = cfg.pro.r_gas_j_kgk * cfg.pro.t_flame_k
    term = (2.0 * g / ((g - 1.0) * rt)) * ((pr ** (2.0 / g)) - (pr ** ((g + 1.0) / g)))
    return pc_pa * at_m2 * math.sqrt(max(0.0, term))

def throat_erosion_rate_m_s(cfg: MotorConfig, pc_pa: float) -> float:
    if (not cfg.fid.physics.enable_throat_erosion) or cfg.mot.throat_erosion_ref_m_s <= 0.0 or pc_pa <= cfg.mot.p_amb_pa:
        return 0.0
    return cfg.mot.throat_erosion_ref_m_s * ((pc_pa / max(cfg.mot.throat_erosion_p_ref_pa, 1.0)) ** cfg.mot.throat_erosion_exp)

def thrust_coeff(cfg: MotorConfig, pc_pa: float) -> float:
    if pc_pa <= cfg.mot.p_amb_pa:
        return 0.0
    if not cfg.fid.physics.use_variable_cf:
        return cfg.mot.cf
    g = cfg.pro.gamma
    eps = max(cfg.mot.expansion_ratio, 1.0)
    # Solve isentropic supersonic area-pressure ratio for pe/pc via bisection
    lo, hi = 1e-6, (2.0 / (g + 1.0)) ** (g / (g - 1.0))
    gamma_term = ((2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))) * math.sqrt(g)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        eps_mid = gamma_term / math.sqrt((2.0 / (g - 1.0)) * max(1e-18, (mid ** (2.0 / g)) - (mid ** ((g + 1.0) / g))))
        if eps_mid > eps:
            lo = mid
        else:
            hi = mid
    pr_e = 0.5 * (lo + hi)
    # Summerfield separation criterion: flow separates when pe < 0.4 * p_amb
    p_sep = 0.4 * cfg.mot.p_amb_pa
    if pc_pa * pr_e < p_sep:
        pr_eff = min(p_sep / pc_pa, (2.0 / (g + 1.0)) ** (g / (g - 1.0)))
        eps_eff = gamma_term / math.sqrt((2.0 / (g - 1.0)) * max(1e-18, (pr_eff ** (2.0 / g)) - (pr_eff ** ((g + 1.0) / g))))
    else:
        pr_eff, eps_eff = pr_e, eps
    cf_ideal = math.sqrt((2.0 * g * g / (g - 1.0)) * ((2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0))) * max(0.0, 1.0 - (pr_eff ** ((g - 1.0) / g)))) + (pr_eff - cfg.mot.p_amb_pa / pc_pa) * eps_eff
    return max(0.0, cfg.mot.cf_efficiency * cf_ideal)

def estimate_eq_pressure_pa(cfg: MotorConfig, kn: float) -> float:
    if kn <= 0.0:
        return cfg.mot.p_amb_pa
    return max((cfg.pro.rho_p * cfg.pro.burn_a * cfg.pro.c_star * kn) ** (1.0 / (1.0 - cfg.pro.burn_n)), cfg.mot.p_amb_pa)

def integrate_chamber_pressure(cfg: MotorConfig, pc_pa_0: float, dt_step: float, ab_0_m2: float, ab_1_m2: float, v_free_0_m3: float, v_free_1_m3: float, at_0_m2: float, at_1_m2: float) -> float:
    """Integrate 0D unsteady chamber pressure ODE over dt_step via RK4, or evaluate quasi-steady equilibrium."""
    if not cfg.fid.physics.use_unsteady_pc_ode:
        return estimate_eq_pressure_pa(cfg, (ab_1_m2 / at_1_m2) if at_1_m2 > 0.0 else 0.0)
    if dt_step <= 0.0:
        return pc_pa_0

    rt = cfg.pro.r_gas_j_kgk * cfg.pro.t_flame_k
    p_amb = cfg.mot.p_amb_pa
    rho_p = cfg.pro.rho_p
    min_vol = cfg.fid.solver.min_free_vol_m3
    n_sub = max(1, cfg.fid.solver.substeps_ode)
    h = dt_step / n_sub
    dab, dat, dv = ab_1_m2 - ab_0_m2, at_1_m2 - at_0_m2, v_free_1_m3 - v_free_0_m3
    dv_dt = dv / dt_step

    def dp_dt(alpha: float, p_pa: float) -> float:
        p_eff = max(p_pa, p_amb)
        ab = ab_0_m2 + alpha * dab
        at = at_0_m2 + alpha * dat
        v_free = max(v_free_0_m3 + alpha * dv, min_vol)
        mdot_gen = rho_p * ab * burn_rate_m_s(cfg, p_eff) if ab > 0.0 else 0.0
        return (rt / v_free) * (mdot_gen - mdot_kg_s(cfg, p_eff, at) - (p_eff / rt) * dv_dt)

    p = pc_pa_0
    for i in range(n_sub):
        a0, a_mid, a1 = i / n_sub, (i + 0.5) / n_sub, (i + 1) / n_sub
        k1 = dp_dt(a0, p)
        k2 = dp_dt(a_mid, p + 0.5 * h * k1)
        k3 = dp_dt(a_mid, p + 0.5 * h * k2)
        k4 = dp_dt(a1, p + h * k3)
        p = max(p_amb, p + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    return p
