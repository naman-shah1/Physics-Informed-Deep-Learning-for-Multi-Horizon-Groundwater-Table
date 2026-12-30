"""
Data Acquisition & Processing Module.
Integrates Live Open-Access APIs:
  - NWIC (National Water Informatics Centre / India-WRIS) CKAN API for Real GW Telemetry
  - NASA POWER Daily API for Surface Meteorology (P, T, RH, Rs, u2)
  - Open-Meteo Archive API for ECMWF ERA5-Land 4-Layer Soil Moisture (theta1 - theta4)
  - ISRIC SoilGrids 2.0 REST API for Sand, Silt, Clay, Bulk Density
  - Physics Featurization: VPD, FAO-56 ET0, ETa, Saxton-Rawls PTFs, Causal IDC
"""

import requests
import urllib3
import json
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from datetime import datetime
from .physics import (
    compute_saturation_vapor_pressure,
    compute_vpd,
    compute_fao56_penman_monteith,
    compute_actual_et,
    saxton_rawls_pedotransfer,
    compute_idc_rainfall
)

# Disable unverified HTTPS warning for NWIC portal
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def fetch_nwic_groundwater_telemetry(
    resource_ids: List[str],
    station_name: str,
    district: Optional[str] = None,
    state: Optional[str] = None,
    batch_size: int = 5000
) -> Tuple[pd.DataFrame, float, float]:
    """
    Fetches real multi-year 6-hourly telemetry data from NWIC CKAN DataStore API,
    converts to daily mean depth below ground level (mbgl), and extracts station coordinates.
    """
    base_url = "https://nwdp.nwic.gov.in/api/3/action/datastore_search"
    all_records = []
    lat, lon = None, None
    
    for rid in resource_ids:
        offset = 0
        filters = {"Station": station_name}
        if district:
            filters["District"] = district
        if state:
            filters["State"] = state
            
        while True:
            params = {
                "resource_id": rid,
                "filters": json.dumps(filters),
                "limit": batch_size,
                "offset": offset
            }
            try:
                resp = requests.get(base_url, params=params, verify=False, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    break
                    
                recs = data.get("result", {}).get("records", [])
                if not recs:
                    break
                    
                all_records.extend(recs)
                total = data.get("result", {}).get("total", 0)
                offset += len(recs)
                if offset >= total:
                    break
            except Exception as e:
                print(f"[!] Warning fetching NWIC resource {rid} at offset {offset}: {e}")
                break
                
    if not all_records:
        raise ValueError(f"No records found on NWIC for Station='{station_name}'")
        
    # Extract metadata from first valid record
    for r in all_records:
        if r.get("Latitude") and r.get("Longitude"):
            try:
                lat = float(r["Latitude"])
                lon = float(r["Longitude"])
                break
            except ValueError:
                continue
                
    # Parse telemetry time and water depth
    parsed = []
    for r in all_records:
        dt_str = r.get("Data Acquisition Time")
        val_str = r.get("Groundwater Level Telemetry 6 Hourly (meter)")
        if not dt_str or val_str is None or val_str == "":
            continue
        try:
            # Telemetry format: "DD-MM-YYYY HH:MM"
            dt = pd.to_datetime(dt_str, format="%d-%m-%Y %H:%M")
            val = float(val_str)
            # In NWIC telemetry, depth is negative: e.g. -8.667 m -> convert to positive mbgl
            depth = abs(val)
            parsed.append({"datetime": dt, "depth_mbgl": depth})
        except Exception:
            continue
            
    df_raw = pd.DataFrame(parsed)
    df_raw = df_raw.drop_duplicates(subset=["datetime"]).sort_values("datetime")
    df_raw.set_index("datetime", inplace=True)
    
    # Resample to daily mean (and preserve day index)
    daily_depth = df_raw["depth_mbgl"].resample("D").mean()
    daily_df = pd.DataFrame({"depth_mbgl": daily_depth})
    daily_df["date"] = daily_df.index
    daily_df.reset_index(drop=True, inplace=True)
    
    return daily_df, lat, lon


def fetch_nasa_power_daily(
    latitude: float,
    longitude: float,
    start_date: str = "20210101",
    end_date: str = "20251231"
) -> pd.DataFrame:
    """
    Fetches daily meteorological series from NASA POWER API.
    Parameters:
      PRECTOTCORR: Precipitation (mm/day)
      T2M: Mean Temperature (°C)
      T2M_MIN, T2M_MAX: Min and Max Temperature (°C)
      RH2M: Relative Humidity (%)
      ALLSKY_SFC_SW_DWN: Downward Solar Radiation (MJ/m^2/day)
      WS2M: Wind Speed (m/s)
    """
    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "PRECTOTCORR,T2M,T2M_MIN,T2M_MAX,RH2M,ALLSKY_SFC_SW_DWN,WS2M",
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": start_date,
        "end": end_date,
        "format": "JSON"
    }
    response = requests.get(base_url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    
    properties = data["properties"]["parameter"]
    dates = list(properties["T2M"].keys())
    
    df = pd.DataFrame({
        "date": pd.to_datetime(dates, format="%Y%m%d"),
        "rainfall_mm": [properties["PRECTOTCORR"].get(d, 0.0) for d in dates],
        "temp_c": [properties["T2M"].get(d, 25.0) for d in dates],
        "temp_min_c": [properties["T2M_MIN"].get(d, 20.0) for d in dates],
        "temp_max_c": [properties["T2M_MAX"].get(d, 30.0) for d in dates],
        "rh_percent": [properties["RH2M"].get(d, 50.0) for d in dates],
        "radiation_mj": [properties["ALLSKY_SFC_SW_DWN"].get(d, 15.0) for d in dates],
        "wind_speed_m_s": [properties["WS2M"].get(d, 2.0) for d in dates]
    })
    df = df.replace(-999.0, np.nan).ffill().bfill()
    return df


def fetch_era5_land_soil_moisture_openmeteo(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """
    Fetches official ECMWF ERA5-Land 4-layer volumetric soil moisture
    (0-7, 7-28, 28-100, 100-255 cm) via Open-Meteo Archive REST API.
    No API key required.
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": (
            "soil_moisture_0_to_7cm_mean,"
            "soil_moisture_7_to_28cm_mean,"
            "soil_moisture_28_to_100cm_mean,"
            "soil_moisture_100_to_255cm_mean"
        ),
        "timezone": "auto"
    }
    resp = requests.get(url, params=params, timeout=90)
    resp.raise_for_status()
    data = resp.json().get("daily", {})
    
    times = pd.to_datetime(data.get("time", []))
    df = pd.DataFrame({
        "date": times,
        "theta_layer1": data.get("soil_moisture_0_to_7cm_mean", []),
        "theta_layer2": data.get("soil_moisture_7_to_28cm_mean", []),
        "theta_layer3": data.get("soil_moisture_28_to_100cm_mean", []),
        "theta_layer4": data.get("soil_moisture_100_to_255cm_mean", [])
    })
    return df.ffill().bfill()


def fetch_soilgrids_properties(
    latitude: float,
    longitude: float
) -> Dict[str, float]:
    """
    Queries SoilGrids 2.0 REST API for point soil texture and bulk density.
    Returns: sand, silt, clay fractions in [0, 1] and bulk density in g/cm^3.
    """
    url = f"https://rest.isric.org/soilgrids/v2.0/properties/query?lon={longitude}&lat={latitude}"
    headers = {"accept": "application/json"}
    try:
        resp = requests.get(url, headers=headers, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        
        layers = data.get("properties", {}).get("layers", [])
        layer_dict = {l["name"]: l for l in layers}
        
        sand_g_kg = layer_dict.get("sand", {}).get("depths", [{}])[0].get("values", {}).get("mean", 400.0)
        silt_g_kg = layer_dict.get("silt", {}).get("depths", [{}])[0].get("values", {}).get("mean", 300.0)
        clay_g_kg = layer_dict.get("clay", {}).get("depths", [{}])[0].get("values", {}).get("mean", 300.0)
        bdod_cg = layer_dict.get("bdod", {}).get("depths", [{}])[0].get("values", {}).get("mean", 140.0)
        
        return {
            "sand_fraction": sand_g_kg / 1000.0,
            "silt_fraction": silt_g_kg / 1000.0,
            "clay_fraction": clay_g_kg / 1000.0,
            "bulk_density": bdod_cg / 100.0
        }
    except Exception:
        # Fallback default loam if network offline
        return {
            "sand_fraction": 0.40,
            "silt_fraction": 0.35,
            "clay_fraction": 0.25,
            "bulk_density": 1.40
        }


def build_real_basin_dataset(
    station_name: str,
    district: str,
    state: str,
    resource_ids: List[str],
    Sy: float,
    basin_label: str = "Basin B (Maharashtra Basalt)"
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Orchestrates the complete live data pipeline:
      1. Pulls real DWLR groundwater level from NWIC.
      2. Pulls NASA POWER daily meteorology for the station coordinates.
      3. Pulls ECMWF ERA5-Land 4-layer soil moisture via Open-Meteo.
      4. Pulls ISRIC SoilGrids 250m soil texture and bulk density.
      5. Computes all physics features (VPD, FAO-56 ET0, ETa, Saxton-Rawls Ksat, IDC delayed rainfall).
    """
    print(f"\n=======================================================")
    print(f" FETCHING OBSERVATIONAL DATA: {station_name} ({district}, {state})")
    print(f"=======================================================")
    
    # 1. Fetch NWIC Groundwater Data
    print(f"[1/4] Querying NWIC CKAN Telemetry for Station='{station_name}'...")
    gw_df, lat, lon = fetch_nwic_groundwater_telemetry(
        resource_ids=resource_ids,
        station_name=station_name,
        district=district,
        state=state
    )
    print(f"  -> Retrieved {len(gw_df)} daily steps. Coordinates: Lat={lat:.4f}, Lon={lon:.4f}")
    
    # Date limits
    min_date = gw_df["date"].min().strftime("%Y-%m-%d")
    max_date = gw_df["date"].max().strftime("%Y-%m-%d")
    print(f"  -> Timeline: {min_date} to {max_date}")
    
    # 2. Fetch Surface Meteorology via NASA POWER
    print(f"[2/4] Fetching Surface Meteorology from NASA POWER ({min_date} to {max_date})...")
    start_str = gw_df["date"].min().strftime("%Y%m%d")
    end_str = gw_df["date"].max().strftime("%Y%m%d")
    met_df = fetch_nasa_power_daily(lat, lon, start_date=start_str, end_date=end_str)
    
    # 3. Fetch 4-Layer ERA5-Land Soil Moisture via Open-Meteo
    print(f"[3/4] Fetching ECMWF ERA5-Land Soil Moisture (4 Layers) via Open-Meteo...")
    sm_df = fetch_era5_land_soil_moisture_openmeteo(lat, lon, start_date=min_date, end_date=max_date)
    
    # 4. Fetch SoilGrids Static Properties
    print(f"[4/4] Fetching Soil Texture and Bulk Density from SoilGrids 250m...")
    soil_props = fetch_soilgrids_properties(lat, lon)
    
    # Merge on date index
    df = pd.merge(gw_df, met_df, on="date", how="left")
    df = pd.merge(df, sm_df, on="date", how="left")
    df = df.sort_values("date").reset_index(drop=True)
    
    # Compute Physics Features
    print("  -> Computing VPD, FAO-56 ET0, Actual ET (ETa), and Saxton-Rawls PTFs...")
    vpd = compute_vpd(df["temp_c"].values, df["rh_percent"].values)
    et0 = compute_fao56_penman_monteith(
        df["temp_c"].values,
        df["rh_percent"].values,
        df["radiation_mj"].values,
        df["wind_speed_m_s"].values
    )
    
    theta_s, theta_fc, ksat = saxton_rawls_pedotransfer(
        soil_props["sand_fraction"],
        soil_props["clay_fraction"],
        soil_props["bulk_density"]
    )
    
    # Depth-weighted 0-100 cm vadose-zone soil moisture across ERA5-Land layers 1-3 (0-7, 7-28, 28-100 cm)
    theta_vadose = (
        0.07 * df["theta_layer1"].values
        + 0.21 * df["theta_layer2"].values
        + 0.72 * df["theta_layer3"].values
    )
    eta_mm = compute_actual_et(et0, theta_vadose, theta_fc)
    
    # Compute Infiltration Delay Convolution (IDC)
    print("  -> Computing Texture-Conditioned Infiltration Delay Convolution (IDC)...")
    # Forward fill temporary missing depth values just for causal transit time calculation
    depth_filled = df["depth_mbgl"].ffill().bfill().values
    delayed_rain = compute_idc_rainfall(
        df["rainfall_mm"].values,
        depth_filled,
        theta_vadose,
        theta_s,
        ksat,
        alpha=2.0,
        eta=3.5,
        max_lag=60
    )
    
    df["vpd_kpa"] = vpd
    df["et0_mm"] = et0
    df["eta_mm"] = eta_mm
    df["idc_delayed_rain"] = delayed_rain
    df["sand_fraction"] = soil_props["sand_fraction"]
    df["silt_fraction"] = soil_props["silt_fraction"]
    df["clay_fraction"] = soil_props["clay_fraction"]
    df["bulk_density"] = soil_props["bulk_density"]
    df["ksat_mm_day"] = ksat
    
    params = {
        "station_name": station_name,
        "district": district,
        "state": state,
        "latitude": lat,
        "longitude": lon,
        "basin_label": basin_label,
        "sand_fraction": soil_props["sand_fraction"],
        "clay_fraction": soil_props["clay_fraction"],
        "silt_fraction": soil_props["silt_fraction"],
        "bulk_density": soil_props["bulk_density"],
        "theta_s": theta_s,
        "theta_fc": theta_fc,
        "ksat_mm_day": ksat,
        "Sy": Sy
    }
    
    print(f"[OK] Observational dataset successfully built: {len(df)} daily steps.")
    print(f"    Ksat={ksat:.1f} mm/d | theta_fc={theta_fc:.3f} | theta_s={theta_s:.3f} | Sy={Sy}")
    return df, params



def generate_benchmark_basin_data(
    basin_type: str = "A",
    n_days: int = 1826,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Synthetic benchmark generator for Basin A (Sand) and Basin B (Clay).
    """
    rng = np.random.RandomState(seed if basin_type == "A" else seed + 100)
    dates = pd.date_range(start="2018-01-01", periods=n_days, freq="D")
    day_of_year = dates.dayofyear.values
    
    if basin_type == "A":
        sand, silt, clay, bd, Sy, base_depth = 0.68, 0.20, 0.12, 1.48, 0.16, 8.0
    else:
        sand, silt, clay, bd, Sy, base_depth = 0.18, 0.34, 0.48, 1.35, 0.025, 12.0
        
    theta_s, theta_fc, ksat = saxton_rawls_pedotransfer(sand, clay, bd)
    monsoon = np.exp(-((day_of_year - 215) ** 2) / (2 * (35 ** 2)))
    temp_c = np.clip(26.0 + 8.0 * np.sin(2 * np.pi * (day_of_year - 60) / 365.25) + rng.normal(0, 1.5, n_days), 8.0, 46.0)
    rh_percent = np.clip(35.0 + 45.0 * monsoon + rng.normal(0, 5.0, n_days), 15.0, 95.0)
    
    rain_occurred = rng.uniform(0, 1, n_days) < (0.05 + 0.50 * monsoon)
    rainfall_mm = np.maximum(0.0, rng.exponential(scale=22.0, size=n_days) * rain_occurred)
    radiation_mj = np.clip(18.0 + 4.0 * np.sin(2 * np.pi * day_of_year / 365) - 6.0 * monsoon + rng.normal(0, 1.0, n_days), 6.0, 26.0)
    wind_speed = np.clip(2.0 + 0.8 * monsoon + rng.normal(0, 0.4, n_days), 0.5, 6.0)
    
    vpd = compute_vpd(temp_c, rh_percent)
    et0 = compute_fao56_penman_monteith(temp_c, rh_percent, radiation_mj, wind_speed)
    
    t1, t2, t3, t4 = theta_fc * 0.75, theta_fc * 0.75, theta_fc * 0.75, theta_fc * 0.75
    theta1, theta2, theta3, theta4 = np.zeros(n_days), np.zeros(n_days), np.zeros(n_days), np.zeros(n_days)
    for i in range(n_days):
        t1 = np.clip(t1 + (rainfall_mm[i] * 0.005) - (vpd[i] * 0.015) - 0.08 * (t1 - theta_fc * 0.4), 0.04, theta_s)
        t2 = np.clip(t2 + 0.20 * (t1 - t2) - 0.03 * (t2 - theta_fc * 0.5), 0.06, theta_s)
        t3 = np.clip(t3 + 0.12 * (t2 - t3) - 0.015 * (t3 - theta_fc * 0.6), 0.08, theta_s)
        t4 = np.clip(t4 + 0.08 * (t3 - t4) - 0.008 * (t4 - theta_fc * 0.7), 0.10, theta_s)
        theta1[i], theta2[i], theta3[i], theta4[i] = t1, t2, t3, t4
        
    eta_mm = compute_actual_et(et0, theta4, theta_fc)
    depth = np.zeros(n_days)
    curr_depth = base_depth
    recharge_scale = (0.35 if basin_type == "A" else 0.18) / (Sy * 1000.0)
    pumping = 0.008 if basin_type == "A" else 0.014
    for i in range(n_days):
        recharge = rainfall_mm[i] * recharge_scale * (max(0.0, (theta4[i] - theta_fc * 0.92) / theta_fc) ** 1.5)
        curr_depth = max(1.5, curr_depth - recharge + pumping + rng.normal(0, 0.004))
        depth[i] = curr_depth
        
    delayed_rain = compute_idc_rainfall(rainfall_mm, depth, theta4, theta_s, ksat, alpha=2.0, eta=3.5, max_lag=60)
    
    df = pd.DataFrame({
        "date": dates, "depth_mbgl": depth, "rainfall_mm": rainfall_mm, "temp_c": temp_c,
        "rh_percent": rh_percent, "vpd_kpa": vpd, "et0_mm": et0, "eta_mm": eta_mm,
        "theta_layer1": theta1, "theta_layer2": theta2, "theta_layer3": theta3, "theta_layer4": theta4,
        "idc_delayed_rain": delayed_rain, "sand_fraction": sand, "silt_fraction": silt,
        "clay_fraction": clay, "bulk_density": bd, "ksat_mm_day": ksat
    })
    params = {
        "basin_type": basin_type, "sand_fraction": sand, "clay_fraction": clay, "silt_fraction": silt,
        "bulk_density": bd, "theta_s": theta_s, "theta_fc": theta_fc, "ksat_mm_day": ksat, "Sy": Sy
    }
    return df, params
