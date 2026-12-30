"""
Physics and Hydrological Formulations
Implements:
  - Saturation Vapor Pressure (es) and Vapor Pressure Deficit (VPD) [Eqs. 1-2]
  - FAO-56 Reference Evapotranspiration (ET0) & Actual Evapotranspiration proxy (ETa) [Eq. 9]
  - Saxton-Rawls Pedotransfer Functions for Ksat, theta_s, theta_fc
  - Brooks-Corey Unsaturated Conductivity & Infiltration Transit Time [Eq. 5]
  - Causal Gamma-Distributed Infiltration Delay Kernel [Eqs. 3-4]
"""

import numpy as np
import math
from typing import Tuple, Union


def compute_saturation_vapor_pressure(T_celsius: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Computes saturation vapor pressure es(T) in kPa using Tetens-like formula (Equation 1).
    es(T) = 0.6108 * exp(17.27 * T / (T + 237.3)) [kPa]
    """
    return 0.6108 * np.exp((17.27 * T_celsius) / (T_celsius + 237.3))


def compute_vpd(T_celsius: Union[float, np.ndarray],
                rh_percent: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Computes Vapor Pressure Deficit (VPD) in kPa (Equation 2).
    VPD = es(T) * (1 - RH / 100) [kPa]
    """
    es = compute_saturation_vapor_pressure(T_celsius)
    rh_clipped = np.clip(rh_percent, 0.0, 100.0)
    vpd = es * (1.0 - rh_clipped / 100.0)
    return np.maximum(0.0, vpd)


def compute_fao56_penman_monteith(
    t_mean: np.ndarray,
    rh_mean: np.ndarray,
    solar_radiation_mj: np.ndarray,
    wind_speed_2m: np.ndarray,
    elevation_m: float = 100.0
) -> np.ndarray:
    """
    Calculates reference evapotranspiration (ET0, mm/day) using FAO-56 Penman-Monteith equation.
    
    Parameters:
      t_mean: Mean daily temperature (°C)
      rh_mean: Mean relative humidity (%)
      solar_radiation_mj: Daily downward shortwave radiation (MJ/m^2/day)
      wind_speed_2m: Wind speed at 2m height (m/s)
      elevation_m: Elevation above sea level (m)
    """
    # Atmospheric pressure (kPa)
    P = 101.3 * (((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)
    # Psychrometric constant gamma (kPa/°C)
    gamma = 0.000665 * P
    
    # Saturation vapor pressure slope delta (kPa/°C)
    es = compute_saturation_vapor_pressure(t_mean)
    delta = 4098.0 * es / ((t_mean + 237.3) ** 2)
    
    # Actual vapor pressure ea (kPa)
    ea = es * np.clip(rh_mean, 0.0, 100.0) / 100.0
    
    # Net radiation Rn (approx 0.77 * Rs for grass reference surface with 0.23 albedo)
    # Assuming G (soil heat flux) ≈ 0 for daily time steps
    Rn = 0.77 * solar_radiation_mj
    
    u2 = np.maximum(0.1, wind_speed_2m)
    
    # FAO-56 Penman-Monteith equation:
    num = 0.408 * delta * Rn + gamma * (900.0 / (t_mean + 273.0)) * u2 * (es - ea)
    den = delta + gamma * (1.0 + 0.34 * u2)
    et0 = num / den
    return np.maximum(0.0, et0)


def compute_actual_et(et0: np.ndarray, theta: np.ndarray, theta_fc: float) -> np.ndarray:
    """
    Actual evapotranspiration proxy: ETa = ET0 * min(1, theta / theta_fc) [Equation 9].
    Avoids introducing free parameters while capturing moisture stress.
    """
    stress_factor = np.clip(theta / max(theta_fc, 1e-4), 0.0, 1.0)
    return np.maximum(0.0, et0 * stress_factor)


def saxton_rawls_pedotransfer(
    sand_fraction: float,
    clay_fraction: float,
    bulk_density: float = 1.40
) -> Tuple[float, float, float]:
    """
    Saxton-Rawls (2006) pedotransfer function to estimate:
      - theta_s (saturated volumetric water content / porosity, m^3/m^3)
      - theta_fc (field capacity at 33 kPa, m^3/m^3)
      - Ksat (saturated hydraulic conductivity, mm/day)
      
    Inputs:
      sand_fraction: sand content in [0, 1]
      clay_fraction: clay content in [0, 1]
      bulk_density: dry bulk density (g/cm^3), typical range [1.1, 1.7]
    """
    S = float(np.clip(sand_fraction, 0.01, 0.98))
    C = float(np.clip(clay_fraction, 0.01, 0.85))
    
    # Saxton-Rawls volumetric water content at 1500 kPa (wilting point theta_1500)
    theta_1500 = -0.024 * S + 0.487 * C + 0.006 * 0.01 + 0.005 * (S * 0.01) - 0.013 * (C * 0.01) + 0.068 * (S * C) + 0.031
    theta_1500 = max(0.02, theta_1500)
    
    # Volumetric water content at 33 kPa (field capacity theta_33)
    theta_33 = -0.251 * S + 0.195 * C + 0.011 * 0.01 + 0.006 * (S * 0.01) - 0.027 * (C * 0.01) + 0.452 * (S * C) + 0.299
    theta_33 = max(theta_1500 + 0.02, theta_33)
    
    # Saturated water content (porosity adjusted for bulk density)
    if bulk_density > 0:
        theta_s = 1.0 - (bulk_density / 2.65)
    else:
        theta_s = 0.332 - 7.251e-4 * S + 0.1276 * np.log10(max(C, 0.01))
    theta_s = float(np.clip(theta_s, max(theta_33 + 0.05, 0.25), 0.65))
    
    # Saturated hydraulic conductivity Ksat (mm/day)
    # Saxton-Rawls lambda parameter:
    B = (np.log(1500.0) - np.log(33.0)) / (np.log(theta_33) - np.log(theta_1500))
    lambda_bc = max(0.1, 1.0 / B)
    # Ksat in mm/hr converted to mm/day
    ksat_mm_hr = 1930.0 * ((theta_s - theta_33) ** (3.0 - lambda_bc))
    ksat_mm_day = max(5.0, float(ksat_mm_hr * 24.0))
    
    return theta_s, theta_33, ksat_mm_day


def compute_transit_time(
    depth_lag1: np.ndarray,
    theta_profile: np.ndarray,
    theta_s: float,
    ksat_mm_day: float,
    eta: float = 1.5,
    kappa: float = 100.0,
    tau_min: float = 0.5,
    tau_max: float = 60.0
) -> np.ndarray:
    """
    Computes infiltration transit time tau_bar based on gravity-drainage physics (Equation 5).
      K(theta) = kappa * Ksat * (theta / theta_s)^eta
      tau_bar = clip( 1000 * depth_{t-1} / [ K(theta) ], tau_min, tau_max )
      
    Note: depth is in meters (m), Ksat is in mm/day, and kappa is a shared dimensionless
    field-to-core effective conductivity multiplier capturing macropore/preferential pathways.
    Depth is converted to mm (1000 * depth) to align units.
    """
    rel_sat = np.clip(theta_profile / max(theta_s, 1e-4), 0.05, 1.0)
    # Effective unsaturated conductivity K(theta) in mm/day:
    K_unsat = max(kappa * ksat_mm_day, 1.0) * (rel_sat ** eta)
    K_unsat = np.maximum(K_unsat, 1e-3)
    
    # depth_lag1 in meters -> convert to mm:
    depth_mm = np.maximum(0.1, depth_lag1 * 1000.0)
    
    tau_bar = depth_mm / K_unsat
    return np.clip(tau_bar, tau_min, tau_max)


def generate_gamma_kernel(alpha: float, beta: float, max_lag: int = 60) -> np.ndarray:
    """
    Generates a discrete, normalized causal gamma delay kernel (Equation 4):
      g(k; alpha, beta) proportional to beta^alpha * k^(alpha - 1) * exp(-beta * k) / Gamma(alpha)
      sum_{k=0}^{max_lag} g(k) = 1.0
    """
    k = np.arange(0, max_lag + 1, dtype=np.float64)
    # Avoid 0^(negative) or 0^0 singularities:
    safe_k = np.maximum(k, 1e-6)
    
    # Compute in log space for numerical stability:
    # log(g) = alpha * log(beta) + (alpha - 1) * log(k) - beta * k - log_gamma(alpha)
    from scipy.special import gammaln
    log_kernel = (alpha * np.log(max(beta, 1e-6)) +
                  (alpha - 1.0) * np.log(safe_k) -
                  beta * safe_k -
                  gammaln(alpha))
    
    kernel = np.exp(log_kernel - np.max(log_kernel))
    kernel_sum = np.sum(kernel)
    if kernel_sum > 0:
        kernel = kernel / kernel_sum
    else:
        kernel = np.zeros_like(kernel)
        kernel[0] = 1.0
    return kernel


def compute_idc_rainfall(
    rainfall: np.ndarray,
    depth: np.ndarray,
    theta: np.ndarray,
    theta_s: float,
    ksat_mm_day: float,
    alpha: float = 2.0,
    eta: float = 1.5,
    kappa: float = 100.0,
    max_lag: int = 60
) -> np.ndarray:
    """
    Infiltration Delay Convolution (IDC, Equations 3-5).
    Produces causal texture-conditioned delayed rainfall signal Idelayed(t).
    
    P(tau) is weighted by the dynamic causal kernel g(t - tau; alpha, beta_tau).
    """
    N = len(rainfall)
    delayed_rain = np.zeros(N, dtype=np.float64)
    
    # Pre-lagged depth d_{tau-1}:
    depth_lag1 = np.roll(depth, 1)
    depth_lag1[0] = depth[0]
    
    # Compute daily mean transit times tau_bar_tau:
    tau_bar = compute_transit_time(depth_lag1, theta, theta_s, ksat_mm_day, eta=eta, kappa=kappa, tau_max=float(max_lag))
    beta_series = alpha / np.maximum(tau_bar, 0.1)
    
    # Causal convolution: water that fell on day tau reaches t >= tau
    for tau in range(N):
        if rainfall[tau] <= 0:
            continue
        kernel = generate_gamma_kernel(alpha, beta_series[tau], max_lag=max_lag)
        # Apply kernel forward from tau:
        end_idx = min(N, tau + max_lag + 1)
        k_len = end_idx - tau
        delayed_rain[tau:end_idx] += rainfall[tau] * kernel[:k_len]
        
    return delayed_rain
