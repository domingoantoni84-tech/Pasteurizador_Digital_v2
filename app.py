import base64
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

try:
    from src.krones_complement import (
        cargar_fuente_krones_complemento,
        proponer_temperaturas_camaras,
        verificar_pesos_pytorch,
    )
except ImportError:
    from pathlib import Path

    def cargar_fuente_krones_complemento(
        carpeta_str: str,
        fallback_db: dict,
        n_zones: int = 11,
    ) -> dict:
        p = Path(carpeta_str) if carpeta_str else Path("data_krones")
        if not p.exists() or not p.is_dir():
            return dict(fallback_db)
        merged = dict(fallback_db)
        for txt_file in sorted(p.glob("*.txt")):
            try:
                lineas = [ln.strip() for ln in txt_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if lineas:
                    rec_key = f"{txt_file.stem} - {lineas[0][:60]}"
                    if rec_key not in merged:
                        base_sample = next(iter(fallback_db.values()), {})
                        merged[rec_key] = {
                            **base_sample,
                            "name": lineas[0][:80],
                            "zone_setpoints_c": adapt_zone_setpoints(base_sample.get("zone_setpoints_c", []), n_zones),
                        }
            except Exception:
                continue
        return merged

    def proponer_temperaturas_camaras(
        max_zone_temps,
        n_zones: int = 11,
        ctrl_df=None,
        recipe_id=None,
        control_modes_str=None,
    ):
        temps = adapt_zone_setpoints(max_zone_temps, n_zones)
        t_min = float(min(temps)) if temps else 24.0
        t_max = float(max(temps)) if temps else 64.0
        modes = [m.strip() for m in str(control_modes_str).split("+") if m.strip()] if control_modes_str else []
        return temps, t_min, t_max, modes

    def verificar_pesos_pytorch(pth_path: str) -> str:
        if pth_path and os.path.exists(pth_path):
            return f"Pesos PyTorch detectados en {pth_path}"
        return ""


try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

st.set_page_config(
    page_title="Simulador Predictivo - Pasteurizador de Cerveza",
    layout="wide",
)

CP_BEER = 4180.0
BOTTLE_IMG_PATHS = ["assets/botella.png", "botella.png"]

VOLUME_DEFAULTS = {
    330: {"can": (57.8, 10.5), "bottle": (61.5, 220.0)},
    340: {"can": (58.0, 11.0), "bottle": (61.8, 230.0)},
    355: {"can": (59.2, 11.5), "bottle": (61.8, 245.0)},
    473: {"can": (66.0, 14.0), "bottle": (68.0, 295.0)},
    500: {"can": (66.0, 14.5), "bottle": (68.5, 310.0)},
    710: {"can": (73.7, 34.0), "bottle": (78.0, 460.0)},
    740: {"can": (75.0, 35.5), "bottle": (79.5, 480.0)},
    970: {"can": (87.0, 42.0), "bottle": (87.4, 665.0)},
    1000: {"can": (88.0, 44.0), "bottle": (88.5, 690.0)},
    1200: {"can": (92.0, 50.0), "bottle": (94.0, 790.0)},
}

MATERIAL_PROPS = {
    "Aluminio (Lata)": {"key": "can", "cp": 900.0, "u_up": 515.0, "u_down": 485.0},
    "Vidrio (Botella)": {"key": "bottle", "cp": 840.0, "u_up": 240.0, "u_down": 225.0},
}

KRONES_DESIGN_SPEC = {
    "project_id": "7025508",
    "quotation": "P1608241",
    "treatment_area_m2": 173.3,
    "treatment_length_m": 20.9,
    "treatment_width_m": 4.146,
    "decks": 2,
    "n_zones": 11,
    "zone_lengths_m": [1.65, 1.65, 1.65, 2.20, 2.20, 2.20, 2.20, 2.20, 1.65, 1.65, 1.65],
    "zone_types": ["rrheat", "rrheat", "rrheat", "past", "past", "past", "past", "past", "rcool", "rcool", "rcool"],
    "zone_connected_to": [11, 10, 9, 4, 5, 6, 7, 8, 3, 2, 1],
    "spray_flow_m3h": [96.0, 96.0, 96.0, 128.0, 128.0, 128.0, 128.0, 128.0, 96.0, 96.0, 96.0],
    "water_content_m3": [1.0, 1.0, 1.0, 1.2, 1.2, 1.2, 1.2, 1.2, 1.0, 1.0, 1.0],
    "max_heating_flow_m3h": [9.5, 9.9, 13.1, 29.2, 10.3, 6.7, 5.5, 9.5, 0.0, 0.0, 0.0],
    "max_cooling_flow_m3h": [39.4, 0.0, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 11.2, 23.6, 43.6],
    "ambient_temp_c": 35.0,
    "freshwater_temp_c": 16.0,
    "chilled_water_temp_c": 10.0,
    "tower_water_temp_c": 22.0,
    "tower_water_phe_temp_c": 24.0,
    "steam_balanced_kgh": 2220.0,
    "steam_worst_case_kgh": 2507.0,
    "steam_design_kgh": 3136.0,
    "steam_run_in_kgh": 5414.0,
    "he_design_flow_m3h_85c": 75.8,
    "design_supply_to_past_c": 85.0,
    "design_return_from_past_c": 55.6,
    "cooling_return_temp_c": 42.5,
    "cooling_flow_m3h": 53.4,
    "buffer_volume_m3": 0.9,
    "total_volume_m3": 13.3,
    "belt_load_kg_m2": 125.9,
    "package_weight_g": 487.0,
    "heat_capacity_jk": 1992.6,
}


def compute_zone_physics_arrays(
    n_zones: int,
    total_len_m: float,
    use_krones_geometry: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Calcula longitudes por zona (m), factores relativos de inercia térmica por cámara
    (basados en contenido de agua 1.0 vs 1.2 m3 y caudal de aspersión 96 vs 128 m3/h)
    y etiquetas funcionales (rrheat / past / rcool) manteniendo total compatibilidad
    con cualquier ajuste manual de número de zonas o longitud total del túnel.
    """
    n_z = max(1, int(n_zones))
    t_len = max(float(total_len_m), 1.0)
    spec_l = np.asarray(KRONES_DESIGN_SPEC["zone_lengths_m"], dtype=float)
    spec_w = np.asarray(KRONES_DESIGN_SPEC["water_content_m3"], dtype=float)
    spec_s = np.asarray(KRONES_DESIGN_SPEC["spray_flow_m3h"], dtype=float)
    spec_types = KRONES_DESIGN_SPEC["zone_types"]

    if use_krones_geometry:
        if n_z == len(spec_l):
            raw_l = spec_l.copy()
        else:
            raw_l = np.interp(
                np.linspace(0.0, 1.0, n_z),
                np.linspace(0.0, 1.0, len(spec_l)),
                spec_l,
            )
        zone_lengths = raw_l * (t_len / float(np.sum(raw_l)))
    else:
        zone_lengths = np.full(n_z, t_len / n_z, dtype=float)

    # Interpolar contenido de agua y caudal de aspersión para escalar tau por cámara
    w_interp = np.interp(np.linspace(0.0, 1.0, n_z), np.linspace(0.0, 1.0, len(spec_w)), spec_w)
    s_interp = np.interp(np.linspace(0.0, 1.0, n_z), np.linspace(0.0, 1.0, len(spec_s)), spec_s)
    # Más agua aumenta tau; mayor aspersión mejora transferencia térmica (reduce ligeramente tau efectivo)
    tau_mult = (w_interp / float(np.mean(spec_w))) / np.sqrt(s_interp / float(np.mean(spec_s)))

    zone_roles = []
    for i in range(n_z):
        src_idx = min(int(round(i * (len(spec_types) - 1) / max(1, n_z - 1))), len(spec_types) - 1)
        zone_roles.append(spec_types[src_idx])

    return zone_lengths, tau_mult, zone_roles


def parse_plant_csv_to_training_samples(
    uploaded_csv,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    speed_ms_default: float,
    rec: dict,
    standby_drop_c: float,
    standby_floor_c: float,
    tau_chamber_min: float,
) -> tuple[list[list[float]], list[list[float]], str]:
    """
    Procesa uno o varios .CSV de planta (o un DataFrame ya combinado) con temperaturas de cámaras,
    UP de proceso, flujo de vapor (caudal) y velocidad de cintas y extrae muestras reales (X, Y).
    """
    if uploaded_csv is None:
        return [], [], ""

    if isinstance(uploaded_csv, pd.DataFrame):
        df_raw = uploaded_csv
        merge_info = ""
    else:
        df_raw, merge_info = merge_separate_plant_csvs(uploaded_csv)
        if df_raw is None:
            return [], [], merge_info or "Error leyendo CSV de proceso."

    if df_raw is None or df_raw.empty:
        return [], [], "El CSV de proceso está vacío."

    cols_low = {str(c).strip().lower(): c for c in df_raw.columns}

    def find_col(patterns):
        for p in patterns:
            if p in cols_low:
                return cols_low[p]
        for k, orig in cols_low.items():
            for p in patterns:
                if p in k:
                    return orig
        return None

    col_up = find_col(["up_proceso", "up", "pu", "ups", "pu_final", "up_acum", "pasteurization_units"])
    col_vel = find_col(["velocidad_cinta", "velocidad", "vel_cinta", "speed", "cinta", "bph"])
    col_vap = find_col(["flujo_vapor", "vapor", "steam", "caudal_vapor", "caudal"])
    col_pos = find_col(["pos_m", "distancia", "posicion", "position"])
    col_dur = find_col(["stop_duration_min", "duracion_parada", "tiempo_parada", "parada_min"])
    col_nstops = find_col(["num_stops", "cantidad_paradas", "n_paradas", "paradas"])
    col_run_bt = find_col(["run_between_min", "marcha_entre", "tiempo_marcha"])
    col_tpk = find_col(["temp_peak", "temp_pico", "t_pico", "max_temp"])

    cam_cols = [
        orig
        for k, orig in cols_low.items()
        if any(tag in k for tag in ("temp_cam", "camara", "cámara", "zone_", "zona_", "t_cam", "t_z"))
    ]

    if col_up is None:
        return [], [], "No se encontró columna de UP de proceso (ej. 'up_proceso', 'UP', 'PU') en el CSV."

    total_len = float(np.sum(zone_lengths_m))
    n_z = len(zone_temps)
    zone_edges = np.cumsum(zone_lengths_m)
    X_real, Y_real = [], []

    # Caso A: Tabla ya resumida por evento (tiene duración de parada explícita)
    if col_dur is not None:
        for _, r in df_raw.iterrows():
            up_val = pd.to_numeric(r[col_up], errors="coerce")
            dur_val = pd.to_numeric(r[col_dur], errors="coerce")
            if pd.isna(up_val) or pd.isna(dur_val):
                continue
            x_q = float(pd.to_numeric(r[col_pos], errors="coerce")) if col_pos else total_len * 0.5
            if np.isnan(x_q):
                x_q = total_len * 0.5
            x_q = float(np.clip(x_q, 0.1, max(total_len - 0.1, 0.2)))

            n_st = int(pd.to_numeric(r[col_nstops], errors="coerce")) if col_nstops else 1
            n_st = max(1, n_st)
            run_bt = float(pd.to_numeric(r[col_run_bt], errors="coerce")) if col_run_bt else (2.5 if n_st > 1 else 0.0)
            if np.isnan(run_bt):
                run_bt = 0.0

            spd_v = float(pd.to_numeric(r[col_vel], errors="coerce")) if col_vel else speed_ms_default
            if np.isnan(spd_v) or spd_v <= 0:
                spd_v = speed_ms_default
            elif spd_v > 5.0:
                # Si viene en cm/min o BPH, normalizar aproximadamente a m/s
                spd_v = spd_v / 6000.0 if spd_v < 2000.0 else speed_ms_default

            z_idx = min(int(np.searchsorted(zone_edges, x_q, side="right")), n_z - 1)
            t_cam = float(zone_temps[z_idx])
            if cam_cols:
                c_vals = [pd.to_numeric(r[c], errors="coerce") for c in cam_cols]
                c_vals = [float(v) for v in c_vals if pd.notna(v)]
                if c_vals:
                    t_cam = float(c_vals[min(z_idx, len(c_vals) - 1)])

            t_prod_est = min(t_cam, float(rec.get("infeed_temp_c", 4.5)) + (t_cam - float(rec.get("infeed_temp_c", 4.5))) * 0.88)
            grad_t = max(0.0, t_cam - t_prod_est)
            t_pk = float(pd.to_numeric(r[col_tpk], errors="coerce")) if col_tpk else max(t_cam, t_prod_est)
            if np.isnan(t_pk):
                t_pk = max(t_cam, t_prod_est)

            feat = [
                x_q / max(total_len, 1.0),
                t_cam / 80.0,
                t_prod_est / 80.0,
                grad_t / 40.0,
                float(dur_val) / 40.0,
                float(standby_drop_c) / 20.0,
                float(standby_floor_c) / 60.0,
                float(tau_chamber_min) / 12.0,
                float(spd_v) / 0.15,
                float(rec["avg_heat_up_coeff"]) * 100.0,
                float(rec["avg_heat_down_coeff"]) * 100.0,
                float(rec["setpoint_pu"]) / 50.0,
                float(n_st) / 6.0,
                float(run_bt) / 10.0,
            ]
            delta_up = max(0.0, float(up_val) - float(rec["setpoint_pu"]) * 0.55)
            targ = [
                float(up_val) / 50.0,
                delta_up / 30.0,
                float(t_pk) / 80.0,
            ]
            X_real.append(feat)
            Y_real.append(targ)

        prefix_m = f"{merge_info} | " if merge_info else ""
        return X_real, Y_real, f"{prefix_m}Extraídas {len(X_real)} muestras de eventos reales del CSV."

    # Caso B: Serie temporal continua (velocidad de cinta, temperaturas de cámaras, vapor y UP)
    up_ser = pd.to_numeric(df_raw[col_up], errors="coerce").ffill().bfill()
    vel_ser = (
        pd.to_numeric(df_raw[col_vel], errors="coerce").fillna(speed_ms_default)
        if col_vel is not None
        else pd.Series(np.full(len(df_raw), speed_ms_default))
    )
    vap_ser = (
        pd.to_numeric(df_raw[col_vap], errors="coerce").ffill().bfill()
        if col_vap is not None
        else pd.Series(np.full(len(df_raw), KRONES_DESIGN_SPEC["steam_balanced_kgh"]))
    )

    # Detectar muestras en parada (velocidad cercana a 0) o caída de vapor por Standby
    v_arr = vel_ser.to_numpy(dtype=float)
    v_pos = v_arr[v_arr > 0]
    v_nom = float(np.median(v_pos)) if len(v_pos) > 0 else speed_ms_default
    is_stop = v_arr <= max(0.05 * v_nom, 1e-4)

    # Detectar ráfagas de paradas y agrupar ventanas cercanas (multi-parada)
    dt_sample_min = 0.25  # 15 s por defecto si no hay timestamp
    col_time = find_col(["timestamp", "fecha", "hora", "time", "tiempo"])
    if col_time is not None:
        t_parsed = pd.to_datetime(df_raw[col_time], errors="coerce")
        if t_parsed.notna().sum() >= 2:
            diffs_m = t_parsed.diff().dt.total_seconds().dropna() / 60.0
            med_dt = float(diffs_m[diffs_m > 0].median()) if (diffs_m > 0).any() else 0.25
            dt_sample_min = float(np.clip(med_dt, 0.01, 10.0))

    stop_segments = []
    in_seg = False
    seg_start = 0
    for idx_s, st_flag in enumerate(is_stop):
        if st_flag and not in_seg:
            in_seg = True
            seg_start = idx_s
        elif not st_flag and in_seg:
            in_seg = False
            stop_segments.append((seg_start, idx_s - 1))
    if in_seg:
        stop_segments.append((seg_start, len(is_stop) - 1))

    # Agrupar paradas separadas por menos de 12 minutos de marcha como secuencia multi-parada
    grouped_events = []
    for seg in stop_segments:
        if not grouped_events:
            grouped_events.append([seg])
        else:
            prev_end = grouped_events[-1][-1][1]
            gap_min = (seg[0] - prev_end) * dt_sample_min
            if gap_min <= 12.0:
                grouped_events[-1].append(seg)
            else:
                grouped_events.append([seg])

    # Si no se detectaron paradas explícitas, muestrear ventanas operativas de la serie
    if not grouped_events:
        step_w = max(1, len(df_raw) // 25)
        for idx_w in range(0, len(df_raw), step_w):
            grouped_events.append([(idx_w, min(idx_w + 1, len(df_raw) - 1))])

    for grp in grouped_events:
        s0 = grp[0][0]
        s1 = grp[-1][1]
        after_idx = min(s1 + max(1, int(round(3.0 / max(dt_sample_min, 0.05)))), len(df_raw) - 1)
        tot_stop_min = sum((b - a + 1) * dt_sample_min for a, b in grp)
        n_st = len(grp)
        if n_st > 1:
            gaps = [(grp[k + 1][0] - grp[k][1]) * dt_sample_min for k in range(n_st - 1)]
            run_bt = float(np.mean(gaps))
        else:
            run_bt = 0.0

        up_before = float(up_ser.iloc[max(0, s0 - 1)])
        up_after = float(up_ser.iloc[after_idx])
        if np.isnan(up_after):
            continue
        up_gain = max(0.0, up_after - up_before)

        # Estimar temperatura media de cámaras de pasteurización en la ventana
        t_cams_row = zone_temps.copy()
        if cam_cols:
            vals_c = [pd.to_numeric(df_raw.iloc[s0][c], errors="coerce") for c in cam_cols]
            vals_c = [float(v) for v in vals_c if pd.notna(v)]
            if vals_c:
                t_cams_row = np.asarray(adapt_zone_setpoints(vals_c, n_z), dtype=float)

        # Estimar caída Standby observada en cámaras >= 55 °C o por reducción de vapor
        hot_mask = t_cams_row >= 55.0
        t_cam_hot = float(np.mean(t_cams_row[hot_mask])) if np.any(hot_mask) else float(np.max(t_cams_row))
        vap_ratio = float(vap_ser.iloc[s0 : s1 + 1].mean()) / max(float(vap_ser.max()), 1.0)
        eff_drop = float(standby_drop_c) * (1.15 - 0.3 * np.clip(vap_ratio, 0.0, 1.0))

        spd_use = v_nom if v_nom < 5.0 else (v_nom / 6000.0 if v_nom < 2000.0 else speed_ms_default)
        # Generar puntos representativos en las zonas calientes del túnel para ese evento real
        for x_frac in (0.35, 0.50, 0.65):
            x_q = total_len * x_frac
            z_idx = min(int(np.searchsorted(zone_edges, x_q, side="right")), n_z - 1)
            t_c_z = float(t_cams_row[z_idx])
            t_p_z = max(float(rec.get("infeed_temp_c", 4.5)), t_c_z - 2.2)
            feat = [
                x_q / max(total_len, 1.0),
                t_c_z / 80.0,
                t_p_z / 80.0,
                max(0.0, t_c_z - t_p_z) / 40.0,
                float(tot_stop_min) / 40.0,
                float(eff_drop) / 20.0,
                float(standby_floor_c) / 60.0,
                float(tau_chamber_min) / 12.0,
                float(spd_use) / 0.15,
                float(rec["avg_heat_up_coeff"]) * 100.0,
                float(rec["avg_heat_down_coeff"]) * 100.0,
                float(rec["setpoint_pu"]) / 50.0,
                float(n_st) / 6.0,
                float(run_bt) / 10.0,
            ]
            targ = [
                float(up_after) / 50.0,
                float(up_gain) / 30.0,
                float(max(t_cam_hot, t_c_z)) / 80.0,
            ]
            X_real.append(feat)
            Y_real.append(targ)

    prefix_m = f"{merge_info} | " if merge_info else ""
    return X_real, Y_real, f"{prefix_m}Extraídas {len(X_real)} muestras reales desde {len(grouped_events)} episodios del CSV de planta."

RECIPES_DB = {
    "001 - 354ml Can - 30 PU, 90000 Bph CS": {
        "product_no": "001",
        "name": "354ml Can - 30 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 30.0,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 42.0, 55.0, 63.0, 64.0, 63.5, 56.0, 43.0, 32.0, 27.0, 24.0],
    },
    "002 - 354ml Can - 10 PU, 90000 Bph CS": {
        "product_no": "002",
        "name": "354ml Can - 10 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 12.2,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 36.0, 48.0, 59.0, 61.0, 60.5, 52.0, 40.0, 31.0, 26.0, 24.0],
    },
    "003 - 354ml Can - 14 PU, 90000 Bph CS": {
        "product_no": "003",
        "name": "354ml Can - 14 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 14.0,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 38.0, 50.0, 60.0, 62.0, 61.5, 53.5, 41.0, 31.5, 26.5, 24.0],
    },
    "004 - 354ml Can - 20 PU, 90000 Bph CS": {
        "product_no": "004",
        "name": "354ml Can - 20 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 20.0,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 40.0, 52.5, 61.5, 63.0, 62.5, 55.0, 42.0, 32.0, 27.0, 24.0],
    },
    "005 - 354ml Can - 35 PU, 85000 Bph CS": {
        "product_no": "005",
        "name": "354ml Can - 35 PU, 85000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 35.0,
        "capacity_bph": 85000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.5, 43.5, 56.0, 63.5, 64.5, 64.0, 56.5, 43.5, 32.0, 27.0, 24.0],
    },
    "006 - 473ml Can - 34 PU, 79000 Bph CS": {
        "product_no": "006",
        "name": "473ml Can - 34 PU, 79000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 35.0,
        "capacity_bph": 79000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 44.0, 57.0, 64.0, 65.0, 64.5, 57.0, 44.0, 32.0, 27.0, 24.0],
    },
    "007 - 473ml Can - 12 PU, 79000 Bph CS": {
        "product_no": "007",
        "name": "473ml Can - 12 PU, 79000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 12.0,
        "capacity_bph": 79000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 36.5, 48.5, 59.5, 61.5, 61.0, 52.5, 40.5, 31.0, 26.0, 24.0],
    },
    "008 - 473ml Can - 15 PU, 79000 Bph CS": {
        "product_no": "008",
        "name": "473ml Can - 15 PU, 79000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 15.0,
        "capacity_bph": 79000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 38.5, 50.5, 60.5, 62.5, 62.0, 54.0, 41.5, 31.5, 26.5, 24.0],
    },
    "009 - 473ml Can - 20 PU, 79000 Bph CS": {
        "product_no": "009",
        "name": "473ml Can - 20 PU, 79000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 20.0,
        "capacity_bph": 79000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 40.5, 53.0, 62.0, 63.5, 63.0, 55.5, 42.5, 32.0, 27.0, 24.0],
    },
    "010 - 473ml Can - 30 PU, 79000 Bph CS": {
        "product_no": "010",
        "name": "473ml Can - 30 PU, 79000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 30.0,
        "capacity_bph": 79000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 43.0, 56.0, 63.5, 64.5, 64.0, 56.5, 43.0, 32.0, 27.0, 24.0],
    },
    "011 - 710ml Can - 30 PU, 60000 Bph CS": {
        "product_no": "011",
        "name": "710ml Can - 30 PU, 60000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 30.0,
        "capacity_bph": 60000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 43.0, 56.0, 63.5, 64.5, 64.0, 56.5, 43.0, 32.0, 27.0, 24.0],
    },
    "012 - 710ml Can - 12 PU, 60000 Bph CS": {
        "product_no": "012",
        "name": "710ml Can - 12 PU, 60000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 12.0,
        "capacity_bph": 60000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 36.5, 48.5, 59.5, 61.5, 61.0, 52.5, 40.5, 31.0, 26.0, 24.0],
    },
    "013 - 710ml Can - 15 PU, 60000 Bph CS": {
        "product_no": "013",
        "name": "710ml Can - 15 PU, 60000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 15.0,
        "capacity_bph": 60000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 38.5, 50.5, 60.5, 62.5, 62.0, 54.0, 41.5, 31.5, 26.5, 24.0],
    },
    "014 - 710ml Can - 20 PU, 60000 Bph CS": {
        "product_no": "014",
        "name": "710ml Can - 20 PU, 60000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 20.0,
        "capacity_bph": 60000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 40.5, 53.0, 62.0, 63.5, 63.0, 55.5, 42.5, 32.0, 27.0, 24.0],
    },
    "015 - 710ml Can - 35 PU, 55000 Bph CS": {
        "product_no": "015",
        "name": "710ml Can - 35 PU, 55000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 35.0,
        "capacity_bph": 55000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.5, 43.5, 56.0, 63.5, 64.5, 64.0, 56.5, 43.5, 32.0, 27.0, 24.0],
    },
    "016 - 355ml Bottle - 30 PU, 85000 Bph CS": {
        "product_no": "016",
        "name": "355ml Bottle - 30 PU, 85000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 30.0,
        "capacity_bph": 85000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 44.0, 57.0, 63.5, 64.5, 64.0, 56.5, 43.0, 32.0, 27.0, 24.0],
    },
    "017 - 355ml Bottle - 10 PU, 85000 Bph CS": {
        "product_no": "017",
        "name": "355ml Bottle - 10 PU, 85000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 10.6,
        "capacity_bph": 85000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 39.0, 52.0, 61.5, 63.0, 62.5, 54.0, 41.5, 31.5, 26.5, 24.0],
    },
    "018 - 355ml Bottle - 15 PU, 85000 Bph CS": {
        "product_no": "018",
        "name": "355ml Bottle - 15 PU, 85000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 15.0,
        "capacity_bph": 85000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 40.5, 53.5, 62.0, 63.5, 63.0, 54.5, 42.0, 31.5, 26.5, 24.0],
    },
    "019 - 355ml Bottle - 20 PU, 85000 Bph CS": {
        "product_no": "019",
        "name": "355ml Bottle - 20 PU, 85000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 20.0,
        "capacity_bph": 85000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 42.0, 55.0, 62.5, 64.0, 63.5, 55.5, 42.5, 32.0, 27.0, 24.0],
    },
    "020 - 355ml Bottle - 35 PU, 78000 Bph CS": {
        "product_no": "020",
        "name": "355ml Bottle - 35 PU, 78000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 35.0,
        "capacity_bph": 78000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.5, 44.5, 57.5, 64.0, 65.0, 64.5, 57.0, 43.5, 32.0, 27.0, 24.0],
    },
    "021 - 975ml Bottle - 30 PU, 21000 Bph CS": {
        "product_no": "021",
        "name": "975ml Bottle - 30 PU, 21000 Bph CS",
        "volume_ml": 975,
        "setpoint_pu": 30.0,
        "capacity_bph": 21000,
        "diameter_m": 0.0874,
        "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989,
        "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 45.0, 58.0, 64.5, 65.5, 65.0, 57.5, 44.0, 32.0, 27.0, 24.0],
    },
    "022 - 975ml Bottle - 12 PU, 21000 Bph CS": {
        "product_no": "022",
        "name": "975ml Bottle - 12 PU, 21000 Bph CS",
        "volume_ml": 975,
        "setpoint_pu": 12.0,
        "capacity_bph": 21000,
        "diameter_m": 0.0874,
        "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989,
        "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 39.5, 52.5, 61.5, 63.0, 62.5, 54.0, 41.5, 31.5, 26.5, 24.0],
    },
    "023 - 975ml Bottle - 15 PU, 21000 Bph CS": {
        "product_no": "023",
        "name": "975ml Bottle - 15 PU, 21000 Bph CS",
        "volume_ml": 975,
        "setpoint_pu": 15.0,
        "capacity_bph": 21000,
        "diameter_m": 0.0874,
        "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989,
        "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 41.0, 54.0, 62.5, 64.0, 63.5, 55.0, 42.0, 31.5, 26.5, 24.0],
    },
    "024 - 975ml Bottle - 20 PU, 21000 Bph CS": {
        "product_no": "024",
        "name": "975ml Bottle - 20 PU, 21000 Bph CS",
        "volume_ml": 975,
        "setpoint_pu": 20.0,
        "capacity_bph": 21000,
        "diameter_m": 0.0874,
        "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989,
        "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 43.0, 56.0, 63.5, 64.5, 64.0, 56.0, 43.0, 32.0, 27.0, 24.0],
    },
    "025 - 975ml Bottle - 35 PU, 19000 Bph CS": {
        "product_no": "025",
        "name": "975ml Bottle - 35 PU, 19000 Bph CS",
        "volume_ml": 975,
        "setpoint_pu": 35.0,
        "capacity_bph": 19000,
        "diameter_m": 0.0874,
        "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989,
        "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.5, 45.5, 58.5, 65.0, 66.0, 65.5, 58.0, 44.5, 32.0, 27.0, 24.0],
    },
    "026 - Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS": {
        "product_no": "026",
        "name": "Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS",
        "volume_ml": 411,
        "setpoint_pu": 10.6,
        "capacity_bph": 85000,
        "diameter_m": 0.06071,
        "heat_capacity_jk": 1733.09,
        "avg_heat_up_coeff": 0.008016,
        "avg_heat_down_coeff": 0.006618,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 21.93,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 33.0, 46.0, 55.5, 60.5, 61.0, 60.5, 43.0, 34.0, 29.0, 22.0],
    },
    "027 - Lata 410 - Fila Quilmes - 14 PU, 85000 Bph CS": {
        "product_no": "027",
        "name": "Lata 410 - Fila Quilmes - 14 PU, 85000 Bph CS",
        "volume_ml": 411,
        "setpoint_pu": 14.0,
        "capacity_bph": 85000,
        "diameter_m": 0.06071,
        "heat_capacity_jk": 1733.09,
        "avg_heat_up_coeff": 0.008016,
        "avg_heat_down_coeff": 0.006618,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 22.5,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 35.0, 48.0, 57.5, 61.5, 62.0, 61.0, 43.5, 34.0, 29.0, 22.5],
    },
    "028 - Lata 410 - Fila Quilmes - 20 PU, 85000 Bph CS": {
        "product_no": "028",
        "name": "Lata 410 - Fila Quilmes - 20 PU, 85000 Bph CS",
        "volume_ml": 411,
        "setpoint_pu": 20.0,
        "capacity_bph": 85000,
        "diameter_m": 0.06071,
        "heat_capacity_jk": 1733.09,
        "avg_heat_up_coeff": 0.008016,
        "avg_heat_down_coeff": 0.006618,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 23.0,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 37.5, 50.5, 59.5, 62.5, 63.0, 61.5, 44.0, 34.5, 29.5, 23.0],
    },
    "029 - Lata 410 - Fila Quilmes - 30 PU, 80000 Bph CS": {
        "product_no": "029",
        "name": "Lata 410 - Fila Quilmes - 30 PU, 80000 Bph CS",
        "volume_ml": 411,
        "setpoint_pu": 30.0,
        "capacity_bph": 80000,
        "diameter_m": 0.06071,
        "heat_capacity_jk": 1733.09,
        "avg_heat_up_coeff": 0.008016,
        "avg_heat_down_coeff": 0.006618,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 24.0,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.5, 40.5, 53.5, 62.0, 64.0, 64.0, 62.0, 44.5, 34.5, 29.5, 24.0],
    },
    "030 - 354ml Can - 12 PU, 90000 Bph CS": {
        "product_no": "030",
        "name": "354ml Can - 12 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 12.0,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 36.0, 48.0, 59.0, 61.0, 60.5, 52.0, 40.0, 31.0, 26.0, 24.0],
    },
    "031 - 354ml Can - 25 PU, 85000 Bph CS": {
        "product_no": "031",
        "name": "354ml Can - 25 PU, 85000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 25.0,
        "capacity_bph": 85000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 41.5, 54.0, 62.5, 63.5, 63.0, 55.5, 42.5, 32.0, 27.0, 24.0],
    },
    "032 - 473ml Can - 25 PU, 75000 Bph CS": {
        "product_no": "032",
        "name": "473ml Can - 25 PU, 75000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 25.0,
        "capacity_bph": 75000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 42.0, 54.5, 62.5, 64.0, 63.5, 56.0, 42.5, 32.0, 27.0, 24.0],
    },
    "033 - 710ml Can - 25 PU, 58000 Bph CS": {
        "product_no": "033",
        "name": "710ml Can - 25 PU, 58000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 25.0,
        "capacity_bph": 58000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 42.0, 54.5, 62.5, 64.0, 63.5, 56.0, 42.5, 32.0, 27.0, 24.0],
    },
    "034 - 355ml Bottle - 25 PU, 80000 Bph CS": {
        "product_no": "034",
        "name": "355ml Bottle - 25 PU, 80000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 25.0,
        "capacity_bph": 80000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 43.0, 56.0, 63.0, 64.5, 64.0, 56.0, 43.0, 32.0, 27.0, 24.0],
    },
    "201 - 710ml Can - 35 PU (Krones 7025508)": {
        "product_no": "201",
        "name": "710ml Can - 35 PU (Krones Ref)",
        "volume_ml": 710,
        "setpoint_pu": 35.0,
        "capacity_bph": 60000,
        "diameter_m": 0.0729,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006526,
        "avg_heat_down_coeff": 0.009950,
        "coldspot_lag_factor": 0.847,
        "infeed_temp_c": 5.0,
        "discharge_temp_c": 30.8,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [28.4, 39.3, 51.5, 64.8, 64.8, 63.8, 63.8, 63.7, 45.3, 33.2, 22.1],
    },
    "104 - 473ml Can - 8 PU BUD (Krones 7025508)": {
        "product_no": "104",
        "name": "473ml Can - 8 PU BUD (Krones Ref)",
        "volume_ml": 473,
        "setpoint_pu": 8.0,
        "capacity_bph": 90000,
        "diameter_m": 0.0660,
        "heat_capacity_jk": 1992.6,
        "avg_heat_up_coeff": 0.009525,
        "avg_heat_down_coeff": 0.011250,
        "coldspot_lag_factor": 0.878,
        "infeed_temp_c": 5.0,
        "discharge_temp_c": 30.7,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [28.3, 37.2, 47.9, 56.5, 58.5, 60.5, 60.5, 60.5, 42.2, 31.8, 21.7],
    },
    "999 - Boil-out": {
        "product_no": "999",
        "name": "Boil-out",
        "volume_ml": 500,
        "setpoint_pu": 1.0,
        "capacity_bph": 0,
        "diameter_m": 0.06,
        "heat_capacity_jk": 2000.0,
        "avg_heat_up_coeff": 0.0,
        "avg_heat_down_coeff": 0.0,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 0.0,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
    },
}

def _img_to_data_uri(img_path: str) -> str:
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def adapt_zone_setpoints(raw_sp, n_zones: int) -> list[float]:
    if not raw_sp:
        base = np.linspace(29.0, 62.5, max(1, n_zones // 2 + 1))
        cool = np.linspace(55.0, 24.0, max(1, n_zones - len(base)))
        arr = np.concatenate([base, cool])[:n_zones]
        arr = np.pad(arr, (0, max(0, n_zones - len(arr))), constant_values=25.0)
        return [round(float(v), 1) for v in arr]
    arr = np.asarray(raw_sp, dtype=float)
    if len(arr) == n_zones:
        return [round(float(v), 1) for v in arr]
    return [
        round(float(v), 1)
        for v in np.interp(np.linspace(0.0, 1.0, n_zones), np.linspace(0.0, 1.0, len(arr)), arr)
    ]


def bph_to_speed_ms(
    bph: float,
    diameter_m: float,
    belt_width_m: float,
    decks: int,
    packing_eff: float = 0.82,
) -> float:
    d_safe = max(float(diameter_m), 0.01)
    footprint = max((d_safe ** 2) / max(packing_eff, 0.2), 1e-4)
    total_per_meter = max(float(belt_width_m) / footprint, 1.0) * max(int(decks), 1)
    return (float(bph) / 3600.0) / total_per_meter


def speed_ms_to_bph(
    speed_ms: float,
    diameter_m: float,
    belt_width_m: float,
    decks: int,
    packing_eff: float = 0.82,
) -> float:
    d_safe = max(float(diameter_m), 0.01)
    footprint = max((d_safe ** 2) / max(packing_eff, 0.2), 1e-4)
    total_per_meter = max(float(belt_width_m) / footprint, 1.0) * max(int(decks), 1)
    return float(speed_ms) * 3600.0 * total_per_meter


def compute_initial_recipe_params(
    volume_ml: int,
    material: str,
    target_pu: float,
    capacity_bph: float,
    decks: int,
    n_zones: int,
    infeed_temp_c: float = 4.5,
    discharge_temp_c: float = 29.5,
) -> dict:
    props = MATERIAL_PROPS[material]
    diam_mm, cont_g = VOLUME_DEFAULTS[int(volume_ml)][props["key"]]
    m_liq_kg = volume_ml * 1e-3 * 1.005
    m_env_kg = cont_g * 1e-3
    d_m = max(diam_mm * 1e-3, 0.01)
    h_m = (4.0 * (volume_ml * 1e-6) / (np.pi * (d_m ** 2))) * 1.08
    area_eff_m2 = np.pi * d_m * h_m + 0.5 * np.pi * (d_m ** 2)
    heat_capacity_jk = m_liq_kg * CP_BEER + m_env_kg * props["cp"]
    return {
        "product_no": f"GEN-{volume_ml}",
        "name": f"{volume_ml}ml {props['key'].upper()} ({decks}P) - {target_pu:.1f} PU",
        "volume_ml": int(volume_ml),
        "setpoint_pu": float(target_pu),
        "capacity_bph": int(round(capacity_bph)),
        "diameter_m": round(d_m, 5),
        "heat_capacity_jk": round(heat_capacity_jk, 2),
        "avg_heat_up_coeff": round((props["u_up"] * area_eff_m2) / heat_capacity_jk, 6),
        "avg_heat_down_coeff": round((props["u_down"] * area_eff_m2) / heat_capacity_jk, 6),
        "infeed_temp_c": float(infeed_temp_c),
        "discharge_temp_c": float(discharge_temp_c),
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": adapt_zone_setpoints(None, n_zones),
    }





def _parse_recetas_dataframe(df_m: pd.DataFrame, origen_label: str, n_zones: int = 11, df_mtz: pd.DataFrame | None = None) -> dict:
    """Convierte un DataFrame de recetas (.csv o .xlsx) al diccionario de recetas de la app."""
    if df_m is None or df_m.empty:
        return {}

    cols_map = {str(c).strip().lower(): c for c in df_m.columns}

    def pick_col(candidates_cols):
        for cc in candidates_cols:
            if cc.lower() in cols_map:
                return cols_map[cc.lower()]
        for k_low, orig in cols_map.items():
            for cc in candidates_cols:
                if cc.lower() in k_low:
                    return orig
        return None

    col_code = pick_col(["Product_Code", "Codigo", "Código", "ID", "Recipe_ID", "No"])
    col_name = pick_col(["Recipe_Name", "Nombre", "Receta", "Producto", "Name", "Description"])
    col_vol = pick_col(["Volume_ml", "Volumen", "Volume", "ml"])
    col_pu = pick_col(["Target_PU", "Setpoint_PU", "PU", "UP"])
    col_bph = pick_col(["Nominal_Speed_BPH", "Capacity_BPH", "BPH", "Velocidad", "Speed"])
    col_ctype = pick_col(["Container_Type", "Envase", "Tipo_Envase", "Material"])

    parsed_db = {}
    for idx, row in df_m.iterrows():
        raw_code = ""
        if col_code is not None and pd.notna(row[col_code]):
            raw_code = str(row[col_code]).strip()
            if raw_code.endswith(".0"):
                raw_code = raw_code[:-2]
        if not raw_code:
            raw_code = f"{idx + 1:03d}"
        pcode = raw_code.zfill(3) if raw_code.isdigit() else raw_code

        rname = ""
        if col_name is not None and pd.notna(row[col_name]):
            rname = str(row[col_name]).strip()
        if not rname or rname.lower() == "nan":
            for c in df_m.columns:
                if c != col_code and pd.notna(row[c]):
                    val_s = str(row[c]).strip()
                    if val_s and not val_s.replace(".", "", 1).replace(",", "", 1).isdigit():
                        rname = val_s
                        break
        if not rname:
            rname = f"Receta {pcode}"

        def to_float_safe(col_obj, default_val):
            if col_obj is not None and pd.notna(row[col_obj]):
                txt_v = str(row[col_obj]).strip().replace(",", ".")
                num_v = pd.to_numeric(txt_v, errors="coerce")
                if pd.notna(num_v):
                    return float(num_v)
            return float(default_val)

        vol_num = to_float_safe(col_vol, 500.0)
        vol_ml = int(round(vol_num)) if vol_num > 0 else 500
        target_pu = to_float_safe(col_pu, 12.0)
        bph_num = to_float_safe(col_bph, 60000.0)
        cap_bph = int(round(bph_num)) if bph_num >= 0 else 60000
        ctype = str(row[col_ctype]).strip() if (col_ctype is not None and pd.notna(row[col_ctype])) else ""

        raw_z = []
        for c in df_m.columns:
            c_low = str(c).strip().lower()
            if ("zone" in c_low or "camara" in c_low or "cámara" in c_low or "temp" in c_low) and (
                "maxtemp" in c_low or "_c" in c_low or "zone_" in c_low or "camara_" in c_low
            ):
                if pd.notna(row[c]):
                    v_num = pd.to_numeric(str(row[c]).strip().replace(",", "."), errors="coerce")
                    if pd.notna(v_num) and float(v_num) >= 0:
                        raw_z.append(float(v_num))

        if not raw_z and df_mtz is not None and idx < len(df_mtz):
            z_nums = pd.to_numeric(df_mtz.iloc[idx, 1:12], errors="coerce")
            raw_z = [float(x) for x in z_nums if pd.notna(x) and float(x) >= 0]

        z_sp = adapt_zone_setpoints(raw_z, n_zones)
        rid_num = int(raw_code) if raw_code.isdigit() else (idx + 1)
        key = f"{pcode} - {rname}"

        parsed_db[key] = {
            "recipe_id": rid_num,
            "product_no": pcode,
            "name": rname,
            "container_type": ctype,
            "volume_ml": vol_ml,
            "setpoint_pu": target_pu,
            "capacity_bph": cap_bph,
            "diameter_m": 0.0874 if vol_ml >= 900 else (0.0737 if vol_ml >= 700 else 0.066),
            "heat_capacity_jk": 4781.46 if vol_ml >= 900 else (3002.76 if vol_ml >= 700 else 1733.0),
            "avg_heat_up_coeff": 0.0020 if "bot" in ctype.lower() and vol_ml >= 900 else (0.0041 if "bot" in ctype.lower() else 0.0065),
            "avg_heat_down_coeff": 0.0018 if "bot" in ctype.lower() and vol_ml >= 900 else (0.0038 if "bot" in ctype.lower() else 0.0064),
            "infeed_temp_c": 4.5,
            "discharge_temp_c": 29.5,
            "min_temp_pu_pickup_c": 55.0,
            "past_par_x": 60.0,
            "past_par_z": 6.946803,
            "zone_setpoints_c": z_sp,
            "source_label": origen_label,
        }
    return parsed_db


def _leer_csv_flexible(fuente_csv) -> pd.DataFrame:
    """Lee un archivo .csv (ruta o UploadedFile) detectando separador (, o ;) y codificación."""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            if hasattr(fuente_csv, "seek"):
                fuente_csv.seek(0)
            df_try = pd.read_csv(fuente_csv, sep=None, engine="python", encoding=enc)
            if df_try is not None and not df_try.empty:
                return df_try
        except Exception:
            continue
    if hasattr(fuente_csv, "seek"):
        fuente_csv.seek(0)
    return pd.read_csv(fuente_csv, sep=";")


def cargar_recetas_maestra_desde_fuente(
    ruta_str: str,
    fallback_db: dict,
    n_zones: int = 11,
    uploaded_csv=None,
) -> tuple[dict, str]:
    """Carga recetas desde un CSV subido, ruta .csv/.xlsx en disco o carpeta .txt."""
    from pathlib import Path

    if uploaded_csv is not None:
        try:
            df_csv = _leer_csv_flexible(uploaded_csv)
            csv_db = _parse_recetas_dataframe(df_csv, f"CSV subido ({getattr(uploaded_csv, 'name', 'recetas.csv')})", n_zones=n_zones)
            if csv_db:
                return csv_db, f"Cargadas {len(csv_db)} recetas desde {getattr(uploaded_csv, 'name', 'CSV')}"
            return dict(fallback_db), "El archivo CSV subido no contenía recetas válidas."
        except Exception as exc:
            return dict(fallback_db), f"Error leyendo CSV subido: {exc}"

    candidatos = []
    if ruta_str and str(ruta_str).strip():
        candidatos.append(Path(str(ruta_str).strip()))
    else:
        for default_name in (
            "recetas_actualizadas.csv",
            "krones_recetas_pasteurizador_normalizado.csv",
            "krones_recetas_pasteurizador_normalizado.xlsx",
            "data_krones",
        ):
            if Path(default_name).exists():
                candidatos.append(Path(default_name))

    for p in candidatos:
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() == ".csv":
            try:
                df_csv = _leer_csv_flexible(p)
                csv_db = _parse_recetas_dataframe(df_csv, p.name, n_zones=n_zones)
                if csv_db:
                    return csv_db, f"Cargadas {len(csv_db)} recetas desde {p.name}"
            except Exception as exc:
                return dict(fallback_db), f"Error leyendo {p.name}: {exc}"

        elif p.is_file() and p.suffix.lower() in (".xlsx", ".xls"):
            try:
                xls = pd.ExcelFile(p)
                hoja_objetivo = None
                for sname in xls.sheet_names:
                    low = sname.strip().lower().replace(" ", "_")
                    if "receta" in low or "maestra" in low or "product" in low:
                        hoja_objetivo = sname
                        break
                if hoja_objetivo is None and xls.sheet_names:
                    hoja_objetivo = xls.sheet_names[0]

                df_m = pd.read_excel(xls, sheet_name=hoja_objetivo)
                df_mtz = None
                for sname in xls.sheet_names:
                    if "maxtemp" in sname.lower() or "zone" in sname.lower():
                        df_mtz = pd.read_excel(xls, sheet_name=sname)
                        break

                excel_db = _parse_recetas_dataframe(df_m, f"{p.name} ({hoja_objetivo})", n_zones=n_zones, df_mtz=df_mtz)
                if excel_db:
                    return excel_db, f"Cargadas {len(excel_db)} recetas desde {p.name} (hoja: {hoja_objetivo})"
            except Exception as exc:
                return dict(fallback_db), f"Error leyendo {p.name}: {exc}"

        elif p.is_dir():
            comp_db = cargar_fuente_krones_complemento(str(p), fallback_db, n_zones=n_zones)
            if comp_db:
                return comp_db, f"Cargadas {len(comp_db)} recetas desde carpeta {p.name}"

    return dict(fallback_db), "Usando recetas precargadas (no se encontró fuente externa)."


def speed_ms_to_cm_min(speed_ms: float) -> float:
    """Convierte velocidad lineal de cinta de m/s a cm/min (1 m/s = 6000 cm/min)."""
    return float(speed_ms) * 6000.0


def simulate_tunnel(
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    rec: dict,
    dx_m: float = 0.15,
):
    t_prod = float(rec["infeed_temp_c"])
    pu_acc = 0.0
    pos_m = 0.0
    x_list, t_list, sp_list, pu_list, z_list = [], [], [], [], []
    safe_speed = max(float(speed_ms), 1e-5)

    lag_f = float(rec.get("coldspot_lag_factor", 1.0))
    t_cs = float(rec["infeed_temp_c"])

    for idx, (z_temp, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        steps = max(1, int(round(float(z_len) / dx_m)))
        step_len = float(z_len) / steps
        step_dt = step_len / safe_speed
        for _ in range(steps):
            k = (
                float(rec["avg_heat_up_coeff"])
                if float(z_temp) >= t_prod
                else float(rec["avg_heat_down_coeff"])
            )
            t_prod = t_prod + (float(z_temp) - t_prod) * (1.0 - np.exp(-k * step_dt))
            if lag_f < 0.999:
                t_cs = t_cs + (t_prod - t_cs) * (1.0 - np.exp(-(k * lag_f) * step_dt))
                t_pu_eval = t_cs
            else:
                t_pu_eval = t_prod
            if t_pu_eval >= float(rec["min_temp_pu_pickup_c"]):
                pu_acc += (step_dt / 60.0) * (
                    10.0 ** ((t_pu_eval - float(rec["past_par_x"])) / float(rec["past_par_z"]))
                )
            pos_m += step_len
            x_list.append(round(pos_m, 2))
            t_list.append(round(t_prod, 2))
            sp_list.append(round(float(z_temp), 1))
            pu_list.append(round(pu_acc, 2))
            z_list.append(f"Cámara {idx}")

    df_prof = pd.DataFrame(
        {
            "Distancia (m)": x_list,
            "Cámara": z_list,
            "Setpoint Cámara (°C)": sp_list,
            "Temperatura de la botella (°C)": t_list,
            "UPs Acumuladas": pu_list,
        }
    )
    return df_prof, float(pu_acc), float(t_prod), float(max(t_list) if t_list else t_prod)


def optimize_setpoints(
    rec: dict,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    base_temps: np.ndarray,
    max_peak_c: float = 63.5,
) -> list[float]:
    n = len(base_temps)
    cut = max(2, n - 2)
    opt_idx = list(range(1, cut)) + list(range(cut, n))
    bounds = [(48.0, 74.0) for _ in range(1, cut)] + [(18.0, 45.0) for _ in range(cut, n)]

    def loss_fn(x):
        cand = base_temps.copy()
        cand[opt_idx] = x
        _, pu_f, t_out, t_peak = simulate_tunnel(cand, zone_lengths_m, speed_ms, rec)
        return (
            12.0 * (pu_f - float(rec["setpoint_pu"])) ** 2
            + 5.0 * max(0.0, t_out - float(rec["discharge_temp_c"])) ** 2
            + 25.0 * max(0.0, t_peak - max_peak_c) ** 2
            + 0.05 * float(np.sum(np.diff(cand) ** 2))
        )

    res = minimize(loss_fn, base_temps[opt_idx].copy(), method="L-BFGS-B", bounds=bounds)
    out = base_temps.copy()
    out[opt_idx] = np.round(res.x, 1)
    return [float(v) for v in out]


def build_plotly_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
    cursor_dist_m: float | None = None,
):
    df_clean = df_prof.copy()
    for col in ["Distancia (m)", "Setpoint Cámara (°C)", "Temperatura de la botella (°C)", "UPs Acumuladas"]:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").ffill().bfill().fillna(0.0)
    df_clean["Cámara"] = df_clean["Cámara"].fillna("Cámara 1").astype(str)

    fig = go.Figure()

    x_pos = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        x_next = x_pos + float(z_len)
        sp_val = round(float(sp_c), 1)
        fig.add_trace(
            go.Bar(
                x=[x_pos],
                y=[sp_val],
                width=[float(z_len)],
                offset=0.0,
                name="Setpoint Cámara (°C)",
                legendgroup="camaras",
                showlegend=(idx == 1),
                marker=dict(
                    color="rgba(29, 111, 242, 0.28)",
                    line=dict(color="rgba(96, 165, 250, 0.85)", width=1.0),
                ),
                hovertemplate=(
                    f"<b>Cámara {idx}</b><br>"
                    f"Tramo: {x_pos:.2f} m – {x_next:.2f} m<br>"
                    f"Setpoint Cámara: <b>{sp_val:.1f} °C</b><extra></extra>"
                ),
            )
        )
        x_pos = x_next

    fig.add_trace(
        go.Scatter(
            x=df_clean["Distancia (m)"],
            y=df_clean["Temperatura de la botella (°C)"],
            mode="lines",
            name="Temp. Botella (°C)",
            line=dict(color="#ff2b2b", width=3.0),
            customdata=np.stack(
                [
                    df_clean["Cámara"].values,
                    df_clean["Setpoint Cámara (°C)"].values,
                    df_clean["UPs Acumuladas"].values,
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>Distancia: %{x:.2f} m</b> (%{customdata[0]})<br>"
                "Setpoint Cámara: <b>%{customdata[1]:.1f} °C</b><br>"
                "Temp. Botella: <b>%{y:.2f} °C</b><br>"
                "UPs Acumuladas: <b>%{customdata[2]:.2f}</b><extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_clean["Distancia (m)"],
            y=df_clean["UPs Acumuladas"],
            mode="lines",
            name="UPs Acumuladas",
            yaxis="y2",
            fill="tozeroy",
            fillcolor="rgba(230, 214, 25, 0.24)",
            line=dict(color="#f5e027", width=2.2),
            customdata=np.stack(
                [
                    df_clean["Cámara"].values,
                    df_clean["Setpoint Cámara (°C)"].values,
                    df_clean["Temperatura de la botella (°C)"].values,
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>Distancia: %{x:.2f} m</b> (%{customdata[0]})<br>"
                "UPs Acumuladas: <b>%{y:.2f}</b><br>"
                "Temp. Botella: <b>%{customdata[2]:.2f} °C</b><br>"
                "Setpoint Cámara: <b>%{customdata[1]:.1f} °C</b><extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=float(max_peak_c),
        line_dash="dash",
        line_color="#ffa500",
        line_width=1.4,
        annotation_text=f"Máx. Temp: {float(max_peak_c):.1f} °C",
        annotation_position="top left",
    )
    fig.add_hline(
        y=float(target_pu),
        yref="y2",
        line_dash="dash",
        line_color="#2ecc71",
        line_width=1.4,
        annotation_text=f"Obj: {float(target_pu):.1f} UP",
        annotation_position="bottom right",
    )

    if cursor_dist_m is not None:
        fig.add_vline(
            x=float(cursor_dist_m),
            line_color="#38bdf8",
            line_width=2.0,
        )

    max_y1 = max(
        float(df_clean["Setpoint Cámara (°C)"].max()) if not df_clean.empty else 65.0,
        float(df_clean["Temperatura de la botella (°C)"].max()) if not df_clean.empty else 65.0,
        float(max_peak_c),
        65.0,
    )
    max_y2 = max(
        float(df_clean["UPs Acumuladas"].max()) if not df_clean.empty else 1.0,
        float(target_pu),
        1.0,
    )

    fig.update_layout(
        title=dict(text=title_text, y=0.98, x=0.0, xanchor="left"),
        height=470,
        hovermode="x unified",
        paper_bgcolor="#111317",
        plot_bgcolor="#111317",
        font=dict(color="#f9fafb"),
        xaxis=dict(
            title="Distancia del Túnel (m)",
            gridcolor="#262b34",
            zeroline=False,
        ),
        yaxis=dict(
            title="Temperatura (°C)",
            range=[0, max_y1 * 1.08],
            gridcolor="#262b34",
            zeroline=False,
        ),
        yaxis2=dict(
            title="UPs Acumuladas",
            overlaying="y",
            side="right",
            range=[0, max_y2 * 1.12],
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#f5e027"),
            titlefont=dict(color="#f5e027"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(24, 27, 32, 0.92)",
            bordercolor="#2d333b",
            borderwidth=1,
        ),
        margin=dict(l=55, r=60, t=115, b=50),
    )
    return fig


def build_matplotlib_fallback(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
    cursor_dist_m: float | None = None,
):
    style_ctx = {
        "figure.facecolor": "#111317",
        "axes.facecolor": "#111317",
        "axes.edgecolor": "#2c313a",
        "axes.labelcolor": "#e5e7eb",
        "xtick.color": "#d1d5db",
        "ytick.color": "#d1d5db",
        "text.color": "#f9fafb",
        "grid.color": "#262b34",
    }
    with plt.rc_context(style_ctx):
        fig, ax1 = plt.subplots(figsize=(11.5, 5.0), dpi=110)

        x_pos = 0.0
        for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
            ax1.bar(
                x_pos,
                float(sp_c),
                width=float(z_len),
                align="edge",
                color="#1d6ff2",
                alpha=0.30,
                edgecolor="#60a5fa",
                linewidth=1.0,
                label="Setpoint Cámara (°C)" if idx == 1 else "_nolegend_",
            )
            x_pos += float(z_len)

        ax1.plot(
            df_prof["Distancia (m)"],
            df_prof["Temperatura de la botella (°C)"],
            color="#ff2b2b",
            linewidth=2.6,
            label="Temp. Botella (°C)",
            zorder=4,
        )
        ax1.axhline(
            float(max_peak_c),
            color="#ffa500",
            linestyle="--",
            linewidth=1.2,
            label=f"Máx. Temp: {max_peak_c:.1f} °C",
            zorder=3,
        )
        if cursor_dist_m is not None:
            ax1.axvline(
                float(cursor_dist_m),
                color="#38bdf8",
                linestyle="-",
                linewidth=1.7,
                label="Posición botella.png",
                zorder=5,
            )

        max_temp_data = max(
            float(df_prof["Temperatura de la botella (°C)"].max()) if not df_prof.empty else 65.0,
            float(np.max(zone_temps)) if len(zone_temps) > 0 else 65.0,
            float(max_peak_c),
        )
        ax1.set_ylim(0.0, max_temp_data * 1.15)
        ax1.set_xlabel("Distancia del Túnel (m)")
        ax1.set_ylabel("Temperatura (°C)")
        ax1.grid(axis="y", linestyle=":", linewidth=0.7)

        ax2 = ax1.twinx()
        ax2.fill_between(
            df_prof["Distancia (m)"],
            0.0,
            df_prof["UPs Acumuladas"],
            color="#e6d619",
            alpha=0.22,
            label="UPs Acumuladas",
            zorder=2,
        )
        ax2.plot(
            df_prof["Distancia (m)"],
            df_prof["UPs Acumuladas"],
            color="#f5e027",
            linewidth=2.1,
            zorder=4,
        )
        ax2.axhline(
            float(target_pu),
            color="#2ecc71",
            linestyle="--",
            linewidth=1.2,
            label=f"Obj: {target_pu:.1f} UP",
            zorder=3,
        )
        max_pu_data = max(
            float(df_prof["UPs Acumuladas"].max()) if not df_prof.empty else 1.0,
            float(target_pu),
            1.0,
        )
        ax2.set_ylim(0.0, max_pu_data * 1.20)
        ax2.set_ylabel("UPs Acumuladas", color="#f5e027")
        ax2.tick_params(axis="y", colors="#f5e027")

        ax1.set_title(title_text, fontsize=11.5, pad=48)

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=3,
            frameon=True,
            facecolor="#181b20",
            edgecolor="#2d333b",
            fontsize=8.3,
        )
        fig.subplots_adjust(top=0.78)
        fig.tight_layout()
        return fig



def simulate_tunnel_with_stoppage_and_standby(
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    rec: dict,
    stop_duration_min: float = 12.0,
    standby_drop_c: float = 10.0,
    standby_floor_c: float = 52.0,
    tau_chamber_min: float = 4.5,
    dt_sec: float = 5.0,
    num_stops: int = 1,
    run_between_min: float = 3.0,
    tau_mult_per_zone: np.ndarray | None = None,
):
    """
    Simula transitorios de parada única o múltiples paradas sucesivas con:
    - Acumulación de UPs propias por gradiente/inercia térmica de las cámaras.
    - Estadio de Standby que enfría cámaras sobrecalentadas (< 55 °C) con constante de tiempo tau_chamber_min.
    - Recuperación térmica y avance espacial entre paradas consecutivas (efecto trinquete e histéresis).
    """
    safe_speed = max(float(speed_ms), 1e-5)
    t_pickup = float(rec.get("min_temp_pu_pickup_c", 55.0))
    par_x = float(rec.get("past_par_x", 60.0))
    par_z = float(rec.get("past_par_z", 6.946803))
    k_up = float(rec["avg_heat_up_coeff"])
    k_down = float(rec["avg_heat_down_coeff"])

    df_nom, _, _, _ = simulate_tunnel(zone_temps, zone_lengths_m, safe_speed, rec, dx_m=0.25)
    if df_nom.empty:
        return pd.DataFrame(), {
            "pu_max_stop": 0.0,
            "pu_mean_stop": 0.0,
            "overpasteurized_pct": 0.0,
            "underpasteurized_pct": 0.0,
            "max_t_stop": 0.0,
            "standby_targets": np.asarray(zone_temps, dtype=float),
        }

    zone_edges = np.cumsum(zone_lengths_m)
    total_len = float(zone_edges[-1])
    n_stops_clean = max(1, int(num_stops))
    per_stop_sec = max(float(stop_duration_min) * 60.0, 0.0) / n_stops_clean
    n_steps_per_stop = max(1, int(round(per_stop_sec / dt_sec))) if per_stop_sec > 0 else 0
    tau_base_sec = max(float(tau_chamber_min) * 60.0, 15.0)
    if tau_mult_per_zone is not None and len(tau_mult_per_zone) == len(zone_temps):
        tau_sec_vec = np.maximum(tau_base_sec * np.asarray(tau_mult_per_zone, dtype=float), 15.0)
    else:
        tau_sec_vec = np.full(len(zone_temps), tau_base_sec, dtype=float)
    run_between_sec = max(float(run_between_min) * 60.0, 0.0)

    standby_targets = np.array(
        [
            min(float(sp) - float(standby_drop_c), float(standby_floor_c))
            if float(sp) >= t_pickup
            else float(sp)
            for sp in zone_temps
        ],
        dtype=float,
    )

    pu_post_stop = []
    pu_delta_stop = []
    t_peak_stop = []
    t_end_stop = []

    for _, row in df_nom.iterrows():
        x_curr = float(row["Distancia (m)"])
        t_prod = float(row["Temperatura de la botella (°C)"])
        pu_acc = float(row["UPs Acumuladas"])
        pu_before = pu_acc
        t_max_local = t_prod

        # Estado térmico dinámico de todas las cámaras (histéresis Standby <-> recuperación)
        ch_temps_dyn = np.asarray(zone_temps, dtype=float).copy()

        for stop_k in range(n_stops_clean):
            if x_curr >= total_len:
                break

            # Fase A: Parada k en la posición x_curr con enfriamiento gradual de cámaras hacia Standby (< 55°C)
            for _ in range(n_steps_per_stop):
                ch_temps_dyn = ch_temps_dyn + (standby_targets - ch_temps_dyn) * (1.0 - np.exp(-dt_sec / tau_sec_vec))
                z_idx = min(int(np.searchsorted(zone_edges, x_curr, side="right")), len(zone_temps) - 1)
                t_ch_local = float(ch_temps_dyn[z_idx])
                k = k_up if t_ch_local >= t_prod else k_down
                t_prod = t_prod + (t_ch_local - t_prod) * (1.0 - np.exp(-k * dt_sec))
                if t_prod >= t_pickup:
                    pu_acc += (dt_sec / 60.0) * (10.0 ** ((t_prod - par_x) / par_z))
                if t_prod > t_max_local:
                    t_max_local = t_prod

            # Fase B: Marcha intermedia entre parada k y parada k+1 (avance espacial + recuperación parcial de cámaras)
            if stop_k < n_stops_clean - 1 and run_between_sec > 0.0 and x_curr < total_len:
                dist_run = min(safe_speed * run_between_sec, total_len - x_curr)
                if dist_run > 0.02:
                    run_steps = max(1, int(round(dist_run / 0.25)))
                    dx_step = dist_run / run_steps
                    dt_step = dx_step / safe_speed
                    for _ in range(run_steps):
                        x_curr += dx_step
                        # Recuperación térmica de cámaras hacia setpoint nominal
                        ch_temps_dyn = ch_temps_dyn + (zone_temps - ch_temps_dyn) * (
                            1.0 - np.exp(-dt_step / (tau_sec_vec * 1.15))
                        )
                        rz_idx = min(int(np.searchsorted(zone_edges, x_curr, side="right")), len(zone_temps) - 1)
                        t_ch_local = float(ch_temps_dyn[rz_idx])
                        k = k_up if t_ch_local >= t_prod else k_down
                        t_prod = t_prod + (t_ch_local - t_prod) * (1.0 - np.exp(-k * dt_step))
                        if t_prod >= t_pickup:
                            pu_acc += (dt_step / 60.0) * (10.0 ** ((t_prod - par_x) / par_z))
                        if t_prod > t_max_local:
                            t_max_local = t_prod

        # Fase C: Reanudación final hasta la descarga del túnel
        rem_dist = total_len - x_curr
        if rem_dist > 0.05:
            rem_steps = max(1, int(round(rem_dist / 0.25)))
            dx_rem = rem_dist / rem_steps
            dt_rem = dx_rem / safe_speed
            for _ in range(rem_steps):
                x_curr += dx_rem
                ch_temps_dyn = ch_temps_dyn + (zone_temps - ch_temps_dyn) * (
                    1.0 - np.exp(-dt_rem / (tau_sec_vec * 1.15))
                )
                rz_idx = min(int(np.searchsorted(zone_edges, x_curr, side="right")), len(zone_temps) - 1)
                t_ch_eff = float(ch_temps_dyn[rz_idx])
                k = k_up if t_ch_eff >= t_prod else k_down
                t_prod = t_prod + (t_ch_eff - t_prod) * (1.0 - np.exp(-k * dt_rem))
                if t_prod >= t_pickup:
                    pu_acc += (dt_rem / 60.0) * (10.0 ** ((t_prod - par_x) / par_z))
                if t_prod > t_max_local:
                    t_max_local = t_prod

        pu_post_stop.append(round(pu_acc, 2))
        pu_delta_stop.append(round(pu_acc - pu_before, 2))
        t_peak_stop.append(round(t_max_local, 2))
        t_end_stop.append(round(t_prod, 2))

    df_res = pd.DataFrame(
        {
            "Distancia de Parada (m)": df_nom["Distancia (m)"].values,
            "Cámara": df_nom["Cámara"].values,
            "Temp. Botella al Parar (°C)": df_nom["Temperatura de la botella (°C)"].values,
            "UPs Previas a Parada": df_nom["UPs Acumuladas"].values,
            "UPs Ganadas en Parada": pu_delta_stop,
            "UPs Finales Totales": pu_post_stop,
            "Temp. Pico en Parada (°C)": t_peak_stop,
            "Temp. Salida Final (°C)": t_end_stop,
        }
    )
    pu_arr = np.asarray(pu_post_stop, dtype=float)
    sp_pu = max(float(rec["setpoint_pu"]), 0.1)
    summary = {
        "pu_max_stop": float(np.max(pu_arr)),
        "pu_mean_stop": float(np.mean(pu_arr)),
        "overpasteurized_pct": float(np.mean(pu_arr > sp_pu * 1.15) * 100.0),
        "underpasteurized_pct": float(np.mean(pu_arr < sp_pu * 0.90) * 100.0),
        "max_t_stop": float(np.max(t_peak_stop)),
        "standby_targets": standby_targets,
    }
    return df_res, summary


def compute_nn_error_metrics(
    df_stop: pd.DataFrame,
    zone_lengths_m: np.ndarray,
    zone_roles: list[str] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """
    Calcula MAE, RMSE, MAPE (%), Sesgo (Bias) y Error Máximo por zona del túnel
    comparando las predicciones de la red neuronal contra la referencia física.
    """
    if df_stop is None or df_stop.empty:
        return {}, pd.DataFrame()

    y_true = pd.to_numeric(df_stop["UPs Finales Totales"], errors="coerce").to_numpy(dtype=float)
    y_pred = pd.to_numeric(df_stop["UPs Predichas Red Neuronal"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(valid):
        return {}, pd.DataFrame()

    yt = y_true[valid]
    yp = y_pred[valid]
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    denom = np.maximum(np.abs(yt), 0.25)
    mape = float(np.mean(abs_err / denom) * 100.0)

    edges = np.cumsum(zone_lengths_m)
    x_vals = pd.to_numeric(df_stop["Distancia de Parada (m)"], errors="coerce").to_numpy(dtype=float)[valid]
    zone_rows = []
    for z_i, z_end in enumerate(edges):
        z_start = 0.0 if z_i == 0 else float(edges[z_i - 1])
        if z_i == len(edges) - 1:
            mask_z = (x_vals >= z_start) & (x_vals <= z_end + 1e-6)
        else:
            mask_z = (x_vals >= z_start) & (x_vals < z_end)
        if not np.any(mask_z):
            z_mid = 0.5 * (z_start + float(z_end))
            nearest_i = int(np.argmin(np.abs(x_vals - z_mid)))
            mask_z = np.zeros_like(x_vals, dtype=bool)
            mask_z[nearest_i] = True

        e_z = err[mask_z]
        ae_z = abs_err[mask_z]
        yt_z = yt[mask_z]
        role_txt = zone_roles[z_i] if (zone_roles and z_i < len(zone_roles)) else "zona"
        zone_rows.append(
            {
                "Zona": f"Cámara {z_i + 1} ({role_txt})",
                "Tramo (m)": f"{z_start:.2f} – {float(z_end):.2f}",
                "MAE (UP)": round(float(np.mean(ae_z)), 3),
                "RMSE (UP)": round(float(np.sqrt(np.mean(e_z ** 2))), 3),
                "Sesgo / Bias (UP)": round(float(np.mean(e_z)), 3),
                "Error Máx. |ΔUP|": round(float(np.max(ae_z)), 3),
                "MAPE (%)": round(float(np.mean(ae_z / np.maximum(np.abs(yt_z), 0.25)) * 100.0), 1),
            }
        )

    df_z_err = pd.DataFrame(zone_rows)
    worst_idx = int(df_z_err["Error Máx. |ΔUP|"].idxmax()) if not df_z_err.empty else 0
    worst_zone = df_z_err.loc[worst_idx, "Zona"] if not df_z_err.empty else "N/A"
    max_err_val = float(df_z_err.loc[worst_idx, "Error Máx. |ΔUP|"]) if not df_z_err.empty else float(np.max(abs_err))

    metrics_summary = {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "bias": bias,
        "max_err": max_err_val,
        "worst_zone": worst_zone,
    }
    return metrics_summary, df_z_err


def merge_separate_plant_csvs(uploaded_files) -> tuple[pd.DataFrame | None, str]:
    """
    Combina múltiples archivos .CSV separados (ej. C5, C6, C7, C8, UP, Caudal de Vapor, Velocidad)
    en un único DataFrame alineado por timestamp o índice de muestra.
    """
    if not uploaded_files:
        return None, ""

    files_list = uploaded_files if isinstance(uploaded_files, (list, tuple)) else [uploaded_files]
    if len(files_list) == 1:
        try:
            df_one = _leer_csv_flexible(files_list[0])
            return df_one, f"Archivo cargado: {getattr(files_list[0], 'name', 'CSV')} ({len(df_one)} filas)."
        except Exception as exc:
            return None, f"Error al leer CSV: {exc}"

    merged_df = None
    loaded_names = []

    for idx_f, f_obj in enumerate(files_list):
        try:
            df_cur = _leer_csv_flexible(f_obj)
        except Exception as exc:
            return None, f"Error leyendo '{getattr(f_obj, 'name', idx_f)}': {exc}"

        if df_cur is None or df_cur.empty:
            continue

        fname = getattr(f_obj, "name", f"archivo_{idx_f + 1}.csv")
        loaded_names.append(fname)
        stem_low = os.path.splitext(fname)[0].strip().lower()

        t_col = None
        for c in df_cur.columns:
            c_low = str(c).strip().lower()
            if any(k in c_low for k in ("timestamp", "fecha", "hora", "time", "tiempo")):
                t_col = c
                break

        df_work = df_cur.copy()
        if t_col is not None:
            df_work["_ts_key"] = pd.to_datetime(df_work[t_col], errors="coerce")
            df_work = df_work.dropna(subset=["_ts_key"]).sort_values("_ts_key")
            df_work["_ts_key"] = df_work["_ts_key"].dt.round("1s")
            df_work = df_work.drop_duplicates(subset=["_ts_key"], keep="last")
        else:
            df_work["_idx_key"] = np.arange(len(df_work))

        rename_map = {}
        for c in df_work.columns:
            if c in ("_ts_key", "_idx_key", t_col):
                continue
            c_low = str(c).strip().lower()
            if c_low in ("valor", "value", "medicion", "medición", "dato", "data", "pv"):
                if "up" in stem_low or "pu" in stem_low:
                    rename_map[c] = "up_proceso"
                elif "vapor" in stem_low or "steam" in stem_low or "caudal" in stem_low:
                    rename_map[c] = "flujo_vapor"
                elif "vel" in stem_low or "cinta" in stem_low or "speed" in stem_low:
                    rename_map[c] = "velocidad_cinta"
                else:
                    rename_map[c] = f"temp_cam_{stem_low}"
        if rename_map:
            df_work = df_work.rename(columns=rename_map)

        if merged_df is not None:
            overlap = [c for c in df_work.columns if c in merged_df.columns and c not in ("_ts_key", "_idx_key")]
            for ov in overlap:
                df_work = df_work.rename(columns={ov: f"{ov}_{idx_f + 1}"})

        if merged_df is None:
            merged_df = df_work
        else:
            join_key = "_ts_key" if ("_ts_key" in merged_df.columns and "_ts_key" in df_work.columns) else "_idx_key"
            if join_key == "_ts_key":
                merged_df = pd.merge_asof(
                    merged_df.sort_values("_ts_key"),
                    df_work.sort_values("_ts_key"),
                    on="_ts_key",
                    direction="nearest",
                    tolerance=pd.Timedelta("15s"),
                )
            else:
                merged_df = pd.merge(merged_df, df_work, on="_idx_key", how="outer").sort_values("_idx_key")

    if merged_df is None or merged_df.empty:
        return None, "No se pudieron combinar los CSV subidos."

    merged_df = merged_df.ffill().bfill()
    return merged_df, f"Combinados {len(loaded_names)} CSV ({', '.join(loaded_names)}) -> {len(merged_df)} filas alineadas."


def train_and_predict_stoppage_nn(
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    rec: dict,
    stop_duration_min: float,
    standby_drop_c: float,
    standby_floor_c: float,
    tau_chamber_min: float,
    epochs: int = 160,
    lr: float = 0.015,
    n_samples: int = 240,
    num_stops: int = 1,
    run_between_min: float = 3.0,
    tau_mult_per_zone: np.ndarray | None = None,
    continue_training: bool = True,
    weights_path: str = "pesos_nn_pasteurizador.npz",
    real_X: list | None = None,
    real_Y: list | None = None,
):
    """
    Entrena o continúa entrenando un perceptrón multicapa (MLP) con persistencia de pesos en disco,
    combinando la física del gemelo digital (11 zonas Krones / configuración manual) con muestras
    reales opcionales extraídas de .CSV de planta.
    """
    rng = np.random.default_rng(42)
    n_z = len(zone_temps)
    total_len = float(np.sum(zone_lengths_m))
    n_stops_clean = max(1, int(num_stops))

    X_rows = []
    Y_rows = []

    # Incluir muestras reales de planta (con peso reforzado) si el usuario subió un CSV
    if real_X and real_Y and len(real_X) == len(real_Y):
        repeat_real = max(1, min(6, int(round(120 / max(len(real_X), 1)))))
        for _ in range(repeat_real):
            X_rows.extend(real_X)
            Y_rows.extend(real_Y)

    # Escenario exacto actual + equivalente 1 sola parada prolongada para aprender ambos regímenes
    scenarios = [
        (
            float(stop_duration_min),
            float(standby_drop_c),
            float(standby_floor_c),
            float(tau_chamber_min),
            1.0,
            0.0,
            n_stops_clean,
            float(run_between_min),
        ),
        (
            float(stop_duration_min),
            float(standby_drop_c),
            float(standby_floor_c),
            float(tau_chamber_min),
            1.0,
            0.0,
            1,
            0.0,
        ),
    ]
    for _ in range(max(n_samples - 2, 30)):
        s_dur = float(rng.uniform(0.0, max(35.0, stop_duration_min * 1.6)))
        s_drop = float(rng.uniform(0.0, 18.0))
        s_floor = float(rng.uniform(46.0, 54.8))
        s_tau = float(rng.uniform(1.5, 10.0))
        spd_mult = float(rng.uniform(0.80, 1.15))
        t_shift = float(rng.uniform(-2.0, 2.0))
        s_count = int(rng.integers(1, max(6, n_stops_clean + 2)))
        s_run = float(rng.uniform(0.5, max(8.0, run_between_min * 1.8))) if s_count > 1 else 0.0
        scenarios.append((s_dur, s_drop, s_floor, s_tau, spd_mult, t_shift, s_count, s_run))

    x_grid = np.linspace(0.25, max(total_len - 0.25, 0.5), 24)
    zone_edges = np.cumsum(zone_lengths_m)

    for s_dur, s_drop, s_floor, s_tau, spd_mult, t_shift, s_count, s_run in scenarios:
        z_cand = np.clip(zone_temps + t_shift, 15.0, 85.0)
        df_s, _ = simulate_tunnel_with_stoppage_and_standby(
            zone_temps=z_cand,
            zone_lengths_m=zone_lengths_m,
            speed_ms=speed_ms * spd_mult,
            rec=rec,
            stop_duration_min=s_dur,
            standby_drop_c=s_drop,
            standby_floor_c=s_floor,
            tau_chamber_min=s_tau,
            dt_sec=10.0,
            num_stops=s_count,
            run_between_min=s_run,
            tau_mult_per_zone=tau_mult_per_zone,
        )
        if df_s.empty:
            continue
        for x_q in x_grid:
            idx_near = int((df_s["Distancia de Parada (m)"] - x_q).abs().idxmin())
            r = df_s.loc[idx_near]
            z_idx = min(int(np.searchsorted(zone_edges, x_q, side="right")), n_z - 1)
            t_cam_init = float(z_cand[z_idx])
            grad_termico = max(0.0, t_cam_init - float(r["Temp. Botella al Parar (°C)"]))
            feat = [
                x_q / max(total_len, 1.0),
                t_cam_init / 80.0,
                float(r["Temp. Botella al Parar (°C)"]) / 80.0,
                grad_termico / 40.0,
                s_dur / 40.0,
                s_drop / 20.0,
                s_floor / 60.0,
                s_tau / 12.0,
                (speed_ms * spd_mult) / 0.15,
                float(rec["avg_heat_up_coeff"]) * 100.0,
                float(rec["avg_heat_down_coeff"]) * 100.0,
                float(rec["setpoint_pu"]) / 50.0,
                float(s_count) / 6.0,
                float(s_run) / 10.0,
            ]
            targ = [
                float(r["UPs Finales Totales"]) / 50.0,
                float(r["UPs Ganadas en Parada"]) / 30.0,
                float(r["Temp. Pico en Parada (°C)"]) / 80.0,
            ]
            X_rows.append(feat)
            Y_rows.append(targ)

    X = np.asarray(X_rows, dtype=np.float32)
    Y = np.asarray(Y_rows, dtype=np.float32)

    loss_history = []
    total_epochs_acc = int(epochs)
    loaded_prev = False
    pth_file = weights_path.replace(".npz", ".pth")

    if TORCH_AVAILABLE:
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(X.shape[1], 56),
            nn.SiLU(),
            nn.Linear(56, 36),
            nn.SiLU(),
            nn.Linear(36, 3),
        )
        if continue_training and os.path.exists(pth_file):
            try:
                ckpt = torch.load(pth_file, map_location="cpu")
                if "state_dict" in ckpt:
                    model.load_state_dict(ckpt["state_dict"])
                    total_epochs_acc = int(ckpt.get("total_epochs", 0)) + int(epochs)
                    loaded_prev = True
            except Exception:
                loaded_prev = False

        eff_lr = float(lr) * (0.45 if loaded_prev else 1.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=eff_lr)
        criterion = nn.HuberLoss(delta=0.15)
        x_t = torch.from_numpy(X)
        y_t = torch.from_numpy(Y)

        model.train()
        for _ in range(int(epochs)):
            optimizer.zero_grad()
            pred = model(x_t)
            loss = criterion(pred, y_t)
            loss.backward()
            optimizer.step()
            loss_history.append(float(loss.item()))

        try:
            torch.save({"state_dict": model.state_dict(), "total_epochs": total_epochs_acc}, pth_file)
        except Exception:
            pass

        model.eval()
        backend_used = (
            f"PyTorch MLP ({total_epochs_acc} épocas acum.)"
            if loaded_prev
            else f"PyTorch MLP ({total_epochs_acc} épocas, nuevo)"
        )

        def predict_fn(x_in: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return model(torch.from_numpy(x_in.astype(np.float32))).numpy()
    else:
        rng_w = np.random.default_rng(42)
        d_in, h1, h2, d_out = X.shape[1], 48, 28, 3
        W1 = rng_w.normal(0, 0.18, (d_in, h1)).astype(np.float32)
        b1 = np.zeros((1, h1), dtype=np.float32)
        W2 = rng_w.normal(0, 0.18, (h1, h2)).astype(np.float32)
        b2 = np.zeros((1, h2), dtype=np.float32)
        W3 = rng_w.normal(0, 0.18, (h2, d_out)).astype(np.float32)
        b3 = np.zeros((1, d_out), dtype=np.float32)

        if continue_training and os.path.exists(weights_path):
            try:
                data_w = np.load(weights_path)
                if data_w["W1"].shape == W1.shape:
                    W1 = data_w["W1"].astype(np.float32)
                    b1 = data_w["b1"].astype(np.float32)
                    W2 = data_w["W2"].astype(np.float32)
                    b2 = data_w["b2"].astype(np.float32)
                    W3 = data_w["W3"].astype(np.float32)
                    b3 = data_w["b3"].astype(np.float32)
                    total_epochs_acc = int(data_w.get("total_epochs", 0)) + int(epochs)
                    loaded_prev = True
            except Exception:
                loaded_prev = False

        eff_lr = float(lr) * (0.45 if loaded_prev else 1.0)
        params = [W1, b1, W2, b2, W3, b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]

        for step_i in range(1, int(epochs) + 1):
            z1 = X @ W1 + b1
            a1 = np.tanh(z1)
            z2 = a1 @ W2 + b2
            a2 = np.tanh(z2)
            out = a2 @ W3 + b3

            diff = out - Y
            loss_val = float(np.mean(diff ** 2))
            loss_history.append(loss_val)

            d_out_g = (2.0 / X.shape[0]) * diff
            gW3 = a2.T @ d_out_g
            gb3 = np.sum(d_out_g, axis=0, keepdims=True)
            da2 = d_out_g @ W3.T
            dz2 = da2 * (1.0 - a2 ** 2)
            gW2 = a1.T @ dz2
            gb2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ W2.T
            dz1 = da1 * (1.0 - a1 ** 2)
            gW1 = X.T @ dz1
            gb1 = np.sum(dz1, axis=0, keepdims=True)

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            for idx_p, (p, g) in enumerate(zip(params, grads)):
                m_adam[idx_p] = 0.9 * m_adam[idx_p] + 0.1 * g
                v_adam[idx_p] = 0.999 * v_adam[idx_p] + 0.001 * (g ** 2)
                m_hat = m_adam[idx_p] / (1.0 - 0.9 ** step_i)
                v_hat = v_adam[idx_p] / (1.0 - 0.999 ** step_i)
                p -= eff_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        try:
            np.savez(
                weights_path,
                W1=W1,
                b1=b1,
                W2=W2,
                b2=b2,
                W3=W3,
                b3=b3,
                total_epochs=np.array(total_epochs_acc),
            )
        except Exception:
            pass

        backend_used = (
            f"NumPy MLP ({total_epochs_acc} épocas acum.)"
            if loaded_prev
            else f"NumPy MLP ({total_epochs_acc} épocas, nuevo)"
        )

        def predict_fn(x_in: np.ndarray) -> np.ndarray:
            a1_p = np.tanh(x_in @ W1 + b1)
            a2_p = np.tanh(a1_p @ W2 + b2)
            return a2_p @ W3 + b3

    # 1) Escenario multi-parada configurado por el usuario
    df_phys, phys_summary = simulate_tunnel_with_stoppage_and_standby(
        zone_temps=zone_temps,
        zone_lengths_m=zone_lengths_m,
        speed_ms=speed_ms,
        rec=rec,
        stop_duration_min=stop_duration_min,
        standby_drop_c=standby_drop_c,
        standby_floor_c=standby_floor_c,
        tau_chamber_min=tau_chamber_min,
        dt_sec=5.0,
        num_stops=n_stops_clean,
        run_between_min=run_between_min,
        tau_mult_per_zone=tau_mult_per_zone,
    )

    # 2) Escenario de contraste: 1 sola parada prolongada de igual tiempo total detenido
    df_single, single_summary = simulate_tunnel_with_stoppage_and_standby(
        zone_temps=zone_temps,
        zone_lengths_m=zone_lengths_m,
        speed_ms=speed_ms,
        rec=rec,
        stop_duration_min=stop_duration_min,
        standby_drop_c=standby_drop_c,
        standby_floor_c=standby_floor_c,
        tau_chamber_min=tau_chamber_min,
        dt_sec=5.0,
        num_stops=1,
        run_between_min=0.0,
        tau_mult_per_zone=tau_mult_per_zone,
    )

    x_eval_multi = []
    x_eval_single = []
    for _, r in df_phys.iterrows():
        x_q = float(r["Distancia de Parada (m)"])
        z_idx = min(int(np.searchsorted(zone_edges, x_q, side="right")), n_z - 1)
        t_cam_init = float(zone_temps[z_idx])
        grad_termico = max(0.0, t_cam_init - float(r["Temp. Botella al Parar (°C)"]))
        base_f = [
            x_q / max(total_len, 1.0),
            t_cam_init / 80.0,
            float(r["Temp. Botella al Parar (°C)"]) / 80.0,
            grad_termico / 40.0,
            float(stop_duration_min) / 40.0,
            float(standby_drop_c) / 20.0,
            float(standby_floor_c) / 60.0,
            float(tau_chamber_min) / 12.0,
            float(speed_ms) / 0.15,
            float(rec["avg_heat_up_coeff"]) * 100.0,
            float(rec["avg_heat_down_coeff"]) * 100.0,
            float(rec["setpoint_pu"]) / 50.0,
        ]
        x_eval_multi.append(base_f + [float(n_stops_clean) / 6.0, float(run_between_min) / 10.0])
        x_eval_single.append(base_f + [1.0 / 6.0, 0.0])

    preds_m = predict_fn(np.asarray(x_eval_multi, dtype=np.float32))
    preds_s = predict_fn(np.asarray(x_eval_single, dtype=np.float32))

    df_phys["UPs Predichas Red Neuronal"] = np.round(np.maximum(preds_m[:, 0] * 50.0, 0.0), 2)
    df_phys["Delta UPs Red Neuronal"] = np.round(np.maximum(preds_m[:, 1] * 30.0, 0.0), 2)
    df_phys["Temp. Pico NN (°C)"] = np.round(preds_m[:, 2] * 80.0, 2)
    df_phys["UPs NN (1 Parada Prolongada)"] = np.round(np.maximum(preds_s[:, 0] * 50.0, 0.0), 2)
    df_phys["UPs Física (1 Parada Prolongada)"] = df_single["UPs Finales Totales"].values

    phys_summary["single_stop_pu_max"] = float(single_summary["pu_max_stop"])
    phys_summary["single_stop_overpasteurized_pct"] = float(single_summary["overpasteurized_pct"])
    phys_summary["single_stop_underpasteurized_pct"] = float(single_summary["underpasteurized_pct"])
    phys_summary["total_epochs_acc"] = int(total_epochs_acc)

    return df_phys, phys_summary, loss_history, backend_used


def build_stoppage_nn_chart(
    df_stop: pd.DataFrame,
    target_pu: float,
    recipe_name: str,
    stop_duration_min: float,
    standby_floor_c: float,
    num_stops: int = 1,
    run_between_min: float = 3.0,
):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_stop["Distancia de Parada (m)"],
            y=df_stop["UPs Previas a Parada"],
            mode="lines",
            name="UPs Acumuladas al Iniciar 1ª Parada",
            line=dict(color="#60a5fa", width=2.0, dash="dot"),
        )
    )
    if int(num_stops) > 1 and "UPs NN (1 Parada Prolongada)" in df_stop.columns:
        fig.add_trace(
            go.Scatter(
                x=df_stop["Distancia de Parada (m)"],
                y=df_stop["UPs NN (1 Parada Prolongada)"],
                mode="lines",
                name=f"Ref. NN: 1 Parada Única ({stop_duration_min:.1f} min)",
                line=dict(color="#a78bfa", width=2.2, dash="dashdot"),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=df_stop["Distancia de Parada (m)"],
            y=df_stop["UPs Finales Totales"],
            mode="lines",
            name=(
                f"Física ({num_stops} paradas × {stop_duration_min / max(1, num_stops):.1f}m + Standby)"
                if int(num_stops) > 1
                else "UPs Finales (Física + Standby < 55°C)"
            ),
            line=dict(color="#f59e0b", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_stop["Distancia de Parada (m)"],
            y=df_stop["UPs Predichas Red Neuronal"],
            mode="lines",
            name=(
                f"Red Neuronal ({num_stops} paradas, Δt marcha {run_between_min:.1f}m)"
                if int(num_stops) > 1
                else "UPs Predichas por Red Neuronal"
            ),
            line=dict(color="#10b981", width=3.1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_stop["Distancia de Parada (m)"],
            y=df_stop["Temp. Pico en Parada (°C)"],
            mode="lines",
            name="Temp. Pico Botella en Parada (°C)",
            yaxis="y2",
            line=dict(color="#ef4444", width=2.0, dash="dash"),
        )
    )
    fig.add_hline(
        y=float(target_pu),
        line_dash="dash",
        line_color="#a3e635",
        annotation_text=f"Objetivo Receta: {target_pu:.1f} UP",
        annotation_position="top left",
    )
    fig.add_hline(
        y=float(target_pu) * 1.15,
        line_dash="dot",
        line_color="#f43f5e",
        annotation_text=f"Límite Sobre-pasteurización (+15%): {target_pu * 1.15:.1f} UP",
        annotation_position="bottom right",
    )
    modo_titulo = (
        f"{num_stops} Paradas ({stop_duration_min / max(1, num_stops):.1f} min c/u, {run_between_min:.1f} min marcha)"
        if int(num_stops) > 1
        else f"1 Parada Prolongada ({stop_duration_min:.1f} min)"
    )
    fig.update_layout(
        title=dict(
            text=(
                f"Predicción NN: {modo_titulo} y Standby "
                f"(Cámaras < {standby_floor_c:.1f} °C) — {recipe_name}"
            ),
            x=0.0,
        ),
        height=450,
        hovermode="x unified",
        paper_bgcolor="#111317",
        plot_bgcolor="#111317",
        font=dict(color="#f9fafb"),
        xaxis=dict(title="Posición Inicial del Envase en el Túnel (m)", gridcolor="#262b34"),
        yaxis=dict(title="Unidades de Pasteurización (UP)", gridcolor="#262b34"),
        yaxis2=dict(
            title=dict(text="Temperatura Pico (°C)", font=dict(color="#ef4444")),
            overlaying="y",
            side="right",
            showgrid=False,
            tickfont=dict(color="#ef4444"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(24, 27, 32, 0.92)",
        ),
        margin=dict(l=55, r=60, t=110, b=50),
    )
    return fig



CUSTOM_RECIPES_CSV = "recetas_guardadas_nn.csv"


def cargar_recetas_guardadas_usuario(n_zones: int = 11) -> dict:
    from pathlib import Path

    p = Path(CUSTOM_RECIPES_CSV)
    if not p.exists():
        return {}
    try:
        df_u = _leer_csv_flexible(p)
        return _parse_recetas_dataframe(df_u, "Guardada desde Simulador / NN", n_zones=n_zones)
    except Exception:
        return {}


def guardar_receta_editada_nn(
    nombre_receta: str,
    codigo_receta: str,
    receta_activa: dict,
    zone_temps_arr: np.ndarray,
    decks: int,
    nn_res: dict | None = None,
) -> tuple[bool, str, dict]:
    from pathlib import Path

    limpio_nombre = str(nombre_receta or "").strip()
    if not limpio_nombre:
        return False, "Ingresa un nombre para grabar la nueva receta.", {}

    limpio_cod = str(codigo_receta or "").strip()
    if not limpio_cod:
        limpio_cod = f"NN-{int(receta_activa.get('volume_ml', 500))}"

    key_rec = f"{limpio_cod} - {limpio_nombre}"
    cap_per_deck = int(max(1, round(float(receta_activa["capacity_bph"]) / max(1, int(decks)))))
    z_sp = [round(float(v), 1) for v in np.asarray(zone_temps_arr, dtype=float)]

    new_entry = {
        **dict(receta_activa),
        "recipe_id": limpio_cod,
        "product_no": limpio_cod,
        "name": limpio_nombre,
        "capacity_bph": cap_per_deck,
        "zone_setpoints_c": z_sp,
        "source_label": "Guardada desde Simulador / NN",
    }
    if nn_res:
        new_entry["nn_tested_stops"] = int(nn_res.get("num_stops", 1))
        new_entry["nn_tested_stop_min"] = float(nn_res.get("stop_min", 0.0))
        new_entry["nn_tested_standby_c"] = float(nn_res.get("standby_floor", 52.0))

    row_dict = {
        "Product_Code": limpio_cod,
        "Recipe_Name": limpio_nombre,
        "Volume_ml": int(receta_activa.get("volume_ml", 500)),
        "Target_PU": float(receta_activa.get("setpoint_pu", 12.0)),
        "Nominal_Speed_BPH": cap_per_deck,
        "Container_Type": "Can" if float(receta_activa.get("avg_heat_up_coeff", 0.005)) >= 0.005 else "Bottle",
        "Heat_Capacity_JK": float(receta_activa.get("heat_capacity_jk", 2000.0)),
        "Heat_Up_Coeff": float(receta_activa.get("avg_heat_up_coeff", 0.006)),
        "Heat_Down_Coeff": float(receta_activa.get("avg_heat_down_coeff", 0.006)),
        "Infeed_Temp_C": float(receta_activa.get("infeed_temp_c", 4.5)),
        "Discharge_Temp_C": float(receta_activa.get("discharge_temp_c", 29.5)),
    }
    for idx_z, val_z in enumerate(z_sp, start=1):
        row_dict[f"Zone_{idx_z}_Temp_C"] = val_z

    p = Path(CUSTOM_RECIPES_CSV)
    df_new = pd.DataFrame([row_dict])
    try:
        if p.exists():
            df_old = _leer_csv_flexible(p)
            code_col = next((c for c in df_old.columns if str(c).strip().lower() in ("product_code", "codigo", "código")), None)
            if code_col is not None:
                df_old = df_old[df_old[code_col].astype(str).str.strip() != limpio_cod]
            df_out = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_out = df_new
        df_out.to_csv(p, index=False, encoding="utf-8-sig")
        msg = f"Receta '{key_rec}' grabada en {CUSTOM_RECIPES_CSV} y disponible en Banco de Recetas."
    except Exception as exc:
        msg = f"Receta '{key_rec}' agregada en sesión actual (no se pudo escribir CSV en disco: {exc})."

    return True, msg, {key_rec: new_entry}


def main():
    st.title("Simulador Predictivo - Pasteurizador de Cerveza")
    st.caption(
        "Generador de Recetas con edición directa de parámetros, setpoints por cámara, "
        "cadencia en BPH (1 o 2 pisos), KPIs y UPs acumuladas."
    )

    if "opt_map" not in st.session_state:
        st.session_state.opt_map = {}


    with st.sidebar:
        st.header("Configuración de Túnel y Receta")
        modo = st.radio(
            "Modo de receta",
            ["Generador de Recetas", "Banco de Recetas"],
        )
        arquitectura = st.selectbox(
            "Arquitectura del Túnel",
            ["1 Piso (Single-Deck)", "2 Pisos (Double-Deck)"],
            index=1,
        )
        decks = 1 if "1 Piso" in arquitectura else 2
        n_zones = st.selectbox("Número de Cámaras / Zonas", [9, 10, 11, 12], index=2)
        total_len = st.number_input(
            "Longitud Total del Túnel (m)",
            min_value=10.0,
            max_value=45.0,
            value=20.9,
            step=0.1,
        )
        belt_width = st.slider(
            "Ancho Útil del Pasteurizador (m)",
            min_value=1.5,
            max_value=6.0,
            value=4.146,
            step=0.05,
        )
        use_krones_geom = st.checkbox(
            "Usar perfil escalonado Krones (1.65m / 2.20m / 1.65m) e inercia por agua/spray",
            value=True,
            help="Si se desactiva, todas las cámaras tienen igual longitud (Longitud Total / N° Zonas).",
            key="chk_krones_geom",
        )

        # Fuente de recetas: .csv (subido o en repo), .xlsx normalizado o carpeta con .txt de Krones
        csv_subido = st.file_uploader(
            "Cargar CSV de recetas actualizadas (.csv)",
            type=["csv"],
            key="uploader_recetas_csv",
        )
        default_fuente = (
            "recetas_actualizadas.csv"
            if os.path.exists("recetas_actualizadas.csv")
            else (
                "krones_recetas_pasteurizador_normalizado.xlsx"
                if os.path.exists("krones_recetas_pasteurizador_normalizado.xlsx")
                else ("data_krones" if os.path.isdir("data_krones") else "")
            )
        )
        fuente_krones_ruta = st.text_input(
            "Ruta local/repo (.csv, .xlsx o carpeta .txt)",
            value=default_fuente,
        )
        recipes_db_activa, fuente_estado_msg = cargar_recetas_maestra_desde_fuente(
            fuente_krones_ruta, RECIPES_DB, n_zones=n_zones, uploaded_csv=csv_subido
        )
        if "custom_recipes_db" not in st.session_state:
            st.session_state.custom_recipes_db = cargar_recetas_guardadas_usuario(n_zones=n_zones)
        if st.session_state.custom_recipes_db:
            adapted_custom = {}
            for k_c, v_c in st.session_state.custom_recipes_db.items():
                v_copy = dict(v_c)
                v_copy["zone_setpoints_c"] = adapt_zone_setpoints(v_c.get("zone_setpoints_c", []), n_zones)
                adapted_custom[k_c] = v_copy
            recipes_db_activa = {**recipes_db_activa, **adapted_custom}
        st.caption(fuente_estado_msg)

        pth_status = verificar_pesos_pytorch("modelo_pasterutizador.pth")
        if pth_status:
            st.caption(pth_status)

        if modo == "Generador de Recetas":
            vol_base = st.selectbox(
                "Volumen base (ml)",
                [330, 340, 355, 473, 500, 710, 740, 970, 1000, 1200],
                index=0,
            )
            material_sel = st.selectbox("Material del envase", list(MATERIAL_PROPS.keys()))
            def_bph = (65000 if "Aluminio" in material_sel else 32000) * decks
            base_rec = compute_initial_recipe_params(
                volume_ml=vol_base,
                material=material_sel,
                target_pu=12.0,
                capacity_bph=def_bph,
                decks=decks,
                n_zones=n_zones,
                infeed_temp_c=4.5,
                discharge_temp_c=29.5,
            )
            rec_token = f"gen_{vol_base}_{material_sel}_{decks}_{n_zones}"
        else:
            receta_key = st.selectbox("Seleccionar receta", list(recipes_db_activa.keys()))
            base_rec = recipes_db_activa[receta_key].copy()
            base_rec["capacity_bph"] = (
                int(base_rec["capacity_bph"] * decks)
                if base_rec["capacity_bph"] > 0
                else 20000 * decks
            )
            rec_token = f"db_{base_rec['product_no']}_{receta_key}_{decks}_{n_zones}"


        st.divider()
        with st.expander("🧠 Red Neuronal: Paradas y Standby (< 55 °C)", expanded=False):
            st.caption(
                "Entrena una red neuronal sobre la receta editada para predecir "
                "la acumulación extra de UPs por gradiente térmico en parada y "
                "el enfriamiento de cámaras en estadio Standby (< 55 °C)."
            )
            nn_num_stops = st.slider(
                "Cantidad de paradas sucesivas",
                min_value=1,
                max_value=6,
                value=3,
                step=1,
                key="nn_num_stops",
            )
            nn_stop_min = st.slider(
                "Tiempo total detenido acumulado (min)",
                min_value=1.0,
                max_value=45.0,
                value=12.0,
                step=0.5,
                key="nn_stop_duration_min",
            )
            nn_run_between = st.slider(
                "Tiempo de marcha entre paradas (min)",
                min_value=0.5,
                max_value=12.0,
                value=2.5,
                step=0.5,
                disabled=(nn_num_stops == 1),
                key="nn_run_between_min",
            )
            nn_standby_floor = st.slider(
                "Techo Standby en cámaras ≥ 55 °C (°C)",
                min_value=45.0,
                max_value=54.5,
                value=52.0,
                step=0.5,
                key="nn_standby_floor_c",
            )
            nn_standby_drop = st.slider(
                "Descenso mínimo de setpoint en Standby (°C)",
                min_value=2.0,
                max_value=18.0,
                value=10.0,
                step=0.5,
                key="nn_standby_drop_c",
            )
            nn_tau_min = st.slider(
                "Inercia térmica de cámara τ (min)",
                min_value=1.0,
                max_value=12.0,
                value=4.5,
                step=0.5,
                key="nn_tau_chamber_min",
            )
            nn_epochs = st.select_slider(
                "Épocas adicionales de entrenamiento NN",
                options=[80, 120, 160, 240, 320],
                value=160,
                key="nn_epochs_slider",
            )
            nn_continue = st.checkbox(
                "Continuar entrenamiento (acumular pesos guardados)",
                value=True,
                key="nn_continue_chk",
            )
            nn_plant_csv = st.file_uploader(
                "CSV(s) reales de planta (podés subir varios por separado: C5..C8, UP, vapor, cinta)",
                type=["csv"],
                accept_multiple_files=True,
                key="nn_plant_csv_uploader",
            )
            nn_train_clicked = st.button(
                "Entrenar / Continuar Red Neuronal",
                use_container_width=True,
                key="btn_train_nn_stoppage",
            )


    st.subheader("Parámetros Editables de la Receta")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        setpoint_pu = st.number_input(
            "setpoint_pu (UPs Obj.)",
            min_value=0.1,
            max_value=150.0,
            value=float(base_rec["setpoint_pu"]),
            step=0.5,
            key=f"p_pu_{rec_token}",
        )
        volumen_ml = st.number_input(
            "Volumen neto (ml)",
            min_value=100,
            max_value=2500,
            value=int(base_rec.get("volume_ml", 330)),
            step=10,
            key=f"p_vol_{rec_token}",
        )
    with p2:
        capacity_bph = st.number_input(
            "capacity_bph (BPH)",
            min_value=500,
            max_value=250000,
            value=int(base_rec["capacity_bph"]),
            step=1000,
            key=f"p_bph_{rec_token}",
        )
        heat_capacity_jk = st.number_input(
            "heat_capacity_jk (J/K)",
            min_value=100.0,
            max_value=20000.0,
            value=float(base_rec["heat_capacity_jk"]),
            step=50.0,
            format="%.2f",
            key=f"p_hc_{rec_token}",
        )
    with p3:
        avg_heat_up_coeff = st.number_input(
            "avg_heat_up_coeff",
            min_value=0.0,
            max_value=0.1,
            value=float(base_rec["avg_heat_up_coeff"]),
            step=0.0005,
            format="%.6f",
            key=f"p_kup_{rec_token}",
        )
        avg_heat_down_coeff = st.number_input(
            "avg_heat_down_coeff",
            min_value=0.0,
            max_value=0.1,
            value=float(base_rec["avg_heat_down_coeff"]),
            step=0.0005,
            format="%.6f",
            key=f"p_kdown_{rec_token}",
        )
    with p4:
        infeed_temp_c = st.number_input(
            "infeed_temp_c (°C)",
            min_value=-2.0,
            max_value=40.0,
            value=float(base_rec["infeed_temp_c"]),
            step=0.5,
            key=f"p_tin_{rec_token}",
        )
        discharge_temp_c = st.number_input(
            "discharge_temp_c (°C)",
            min_value=0.0,
            max_value=50.0,
            value=float(base_rec["discharge_temp_c"]),
            step=0.5,
            key=f"p_tout_{rec_token}",
        )

    diam_from_vol_m = (
        max(
            ((volumen_ml * 1e-6) / (np.pi * 0.08)) ** 0.5,
            float(base_rec.get("diameter_m", 0.065)),
        )
        if modo == "Generador de Recetas"
        else float(base_rec.get("diameter_m", 0.065))
    )

    receta_activa = {
        **base_rec,
        "min_temp_pu_pickup_c": 55.0,
        "name": f"{base_rec['name']} | {volumen_ml}ml | {setpoint_pu:.1f} PU",
        "volume_ml": int(volumen_ml),
        "setpoint_pu": float(setpoint_pu),
        "capacity_bph": int(capacity_bph),
        "heat_capacity_jk": float(heat_capacity_jk),
        "avg_heat_up_coeff": float(avg_heat_up_coeff),
        "avg_heat_down_coeff": float(avg_heat_down_coeff),
        "infeed_temp_c": float(infeed_temp_c),
        "discharge_temp_c": float(discharge_temp_c),
        "diameter_m": diam_from_vol_m,
    }

    speed_ms = bph_to_speed_ms(capacity_bph, receta_activa["diameter_m"], belt_width, decks)
    bph_real = speed_ms_to_bph(speed_ms, receta_activa["diameter_m"], belt_width, decks)

    propuesta_camaras, ctrl_t_min, ctrl_t_max, ctrl_modes = proponer_temperaturas_camaras(
        max_zone_temps=receta_activa.get("zone_setpoints_c", []),
        n_zones=n_zones,
        ctrl_df=None,
        recipe_id=receta_activa.get("recipe_id"),
        control_modes_str="+".join(receta_activa.get("ctrl_modes", []))
        if receta_activa.get("ctrl_modes")
        else None,
    )
    if modo == "Banco de Recetas":
        modes_txt = f" | Modos: {' + '.join(ctrl_modes)}" if ctrl_modes else ""
        st.info(
            f"Propuesta automática de cámaras desde MaxSetpointTemperatureZone y CTRL_Strategy "
            f"(Rango: {ctrl_t_min:.1f} °C – {ctrl_t_max:.1f} °C{modes_txt})."
        )
        active_temps = propuesta_camaras
    else:
        active_temps = st.session_state.opt_map.get(rec_token, propuesta_camaras)
    zone_lengths, tau_mult_zones, zone_roles = compute_zone_physics_arrays(n_zones, total_len, use_krones_geometry=use_krones_geom)

    st.subheader("Variables Operativas: Setpoints de Temperatura por Cámara")
    zone_temps = []
    for start_i in range(0, n_zones, 6):
        row_cols = st.columns(6)
        for j in range(6):
            idx = start_i + j
            if idx < n_zones:
                with row_cols[j]:
                    val = st.number_input(
                        f"Cámara {idx + 1} (°C)",
                        min_value=10.0,
                        max_value=95.0,
                        value=float(active_temps[idx]),
                        step=0.5,
                        key=f"sp_{rec_token}_{idx}",
                    )
                    zone_temps.append(val)

    zone_temps_arr = np.asarray(zone_temps, dtype=float)

    if st.button("Auto-optimizar Setpoints para UPs Objetivo"):
        st.session_state.opt_map[rec_token] = optimize_setpoints(
            receta_activa, zone_lengths, speed_ms, zone_temps_arr
        )
        st.rerun()

    df_prof, pu_final, t_discharge, t_peak = simulate_tunnel(
        zone_temps_arr, zone_lengths, speed_ms, receta_activa
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "UPs Acumuladas Predichas",
        f"{pu_final:.2f}",
        delta=f"Obj: {receta_activa['setpoint_pu']:.1f}",
    )
    k2.metric("Cadencia Operativa", f"{bph_real:,.0f} BPH", delta=arquitectura)
    speed_cm_min = speed_ms_to_cm_min(speed_ms)
    k3.metric("Velocidad Cinta", f"{speed_cm_min:,.1f} cm/min", delta=f"{speed_ms:.4f} m/s")
    k4.metric(
        "Temp. Descarga",
        f"{t_discharge:.2f} °C",
        delta=f"Lím: {receta_activa['discharge_temp_c']:.1f} °C",
    )
    k5.metric("Temp. Pico Botella", f"{t_peak:.2f} °C")

    max_dist = float(df_prof["Distancia (m)"].max()) if not df_prof.empty else float(total_len)
    default_cursor = round(min(max_dist, max(0.0, total_len * 0.65)), 2)

    with st.expander("📋 Especificaciones de Diseño Pasteurizador Físico ", expanded=False):
        st.caption(
            f"Referencia teórica Krones: 20.9 m × 4.146 m (173.3 m², 2 pisos) | "
            f"Vapor diseño: {KRONES_DESIGN_SPEC['steam_design_kgh']:.0f} kg/h (Balance: {KRONES_DESIGN_SPEC['steam_balanced_kgh']:.0f} kg/h, Run-in: {KRONES_DESIGN_SPEC['steam_run_in_kgh']:.0f} kg/h) | "
            f"Suministro/Retorno Past: {KRONES_DESIGN_SPEC['design_supply_to_past_c']:.1f} °C / {KRONES_DESIGN_SPEC['design_return_from_past_c']:.1f} °C | "
            f"Chilled Water: {KRONES_DESIGN_SPEC['chilled_water_temp_c']:.1f} °C | Tower Water: {KRONES_DESIGN_SPEC['tower_water_temp_c']:.1f} °C."
        )
        df_z_spec = pd.DataFrame(
            {
                "Cámara": [f"Cámara {i + 1}" for i in range(n_zones)],
                "Función": zone_roles,
                "Longitud Activa (m)": np.round(zone_lengths, 3),
                "Setpoint Actual (°C)": np.round(zone_temps_arr, 1),
                "Factor Inercia τ": np.round(tau_mult_zones, 3),
            }
        )
        st.dataframe(df_z_spec, use_container_width=True, hide_index=True)

    st.markdown("### Cursor de Botella (`botella.png`) en el Túnel")
    dist_cursor = st.slider(
        "Desliza para mover la botella a lo largo del túnel (m)",
        min_value=0.0,
        max_value=max(max_dist, 0.1),
        value=min(default_cursor, max(max_dist, 0.1)),
        step=0.1,
        key="cursor_botella_tunnel",
    )

    bottle_img_path = next((p for p in BOTTLE_IMG_PATHS if os.path.exists(p)), None)
    if not df_prof.empty:
        idx_near = int((df_prof["Distancia (m)"] - dist_cursor).abs().idxmin())
        row_c = df_prof.loc[idx_near]
        pos_pct = min(
            max((float(row_c["Distancia (m)"]) / max(max_dist, 0.1)) * 100.0, 0.0),
            96.0,
        )

        if bottle_img_path:
            uri = _img_to_data_uri(bottle_img_path)
            visual_html = f"""
            <div style="position:relative; width:100%; height:98px; background:#141820; border:1px solid #2b313c; border-radius:8px; margin-bottom:10px; overflow:hidden;">
                <div style="position:absolute; left:0; right:0; bottom:10px; height:4px; background:#374151;"></div>
                <div style="position:absolute; left:{pos_pct:.1f}%; bottom:12px; transform:translateX(-50%); text-align:center;">
                    <img src="{uri}" alt="botella.png" style="height:70px; width:auto; filter:drop-shadow(0 2px 6px rgba(0,0,0,0.65));" />
                </div>
            </div>
            """
            st.markdown(visual_html, unsafe_allow_html=True)
        else:
            st.caption(
                "Coloca `botella.png` en `assets/botella.png` o en la raíz del proyecto "
                "para mostrar la imagen del cursor."
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Posición / Cámara",
            f"{float(row_c['Distancia (m)']):.2f} m",
            delta=str(row_c["Cámara"]),
        )
        c2.metric("Setpoint Cámara (°C)", f"{float(row_c['Setpoint Cámara (°C)']):.1f} °C")
        c3.metric(
            "Temperatura de la botella (°C)",
            f"{float(row_c['Temperatura de la botella (°C)']):.2f} °C",
        )
        c4.metric("UPs Acumuladas", f"{float(row_c['UPs Acumuladas']):.2f}")

    chart_title = f"Perfil Térmico y UPs Acumuladas — {receta_activa['name']}"
    try:
        fig_pl = build_plotly_chart(
            df_prof=df_prof,
            zone_temps=zone_temps_arr,
            zone_lengths_m=zone_lengths,
            target_pu=float(receta_activa["setpoint_pu"]),
            max_peak_c=63.5,
            title_text=chart_title,
            cursor_dist_m=float(dist_cursor),
        )
        st.plotly_chart(fig_pl, use_container_width=True)
    except Exception:
        fig_fb = build_matplotlib_fallback(
            df_prof=df_prof,
            zone_temps=zone_temps_arr,
            zone_lengths_m=zone_lengths,
            target_pu=float(receta_activa["setpoint_pu"]),
            max_peak_c=63.5,
            title_text=chart_title,
            cursor_dist_m=float(dist_cursor),
        )
        st.pyplot(fig_fb, use_container_width=True)
        plt.close(fig_fb)

    if not df_prof.empty:
        exp_col1, exp_col2, _ = st.columns([1.2, 1.2, 3.6])
        csv_bytes = df_prof.to_csv(index=False).encode("utf-8-sig")
        with exp_col1:
            st.download_button(
                label="Descargar Perfil (CSV)",
                data=csv_bytes,
                file_name=f"perfil_pasteurizador_{receta_activa['product_no']}.csv",
                mime="text/csv",
                key=f"dl_csv_{rec_token}",
            )
        try:
            import io

            xlsx_buf = io.BytesIO()
            with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
                df_prof.to_excel(writer, index=False, sheet_name="Perfil_Simulado")
            with exp_col2:
                st.download_button(
                    label="Descargar Perfil (Excel)",
                    data=xlsx_buf.getvalue(),
                    file_name=f"perfil_pasteurizador_{receta_activa['product_no']}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"dl_xlsx_{rec_token}",
                )
        except Exception:
            pass



    st.divider()
    with st.expander(
        "🧠 Simulador Neuronal de Paradas de Proceso y Estadio Standby (< 55 °C)",
        expanded=bool(nn_train_clicked or ("nn_stoppage_result" in st.session_state)),
    ):
        st.markdown(
            "Predice cómo reacciona cada envase dentro del túnel ante una **parada de línea**, "
            "considerando la **acumulación de UPs propias por gradiente térmico** entre la cámara "
            "y el producto mientras se ejecuta el **estadio de Standby (bajada de cámaras por debajo de 55 °C)**."
        )

        if nn_train_clicked:
            with st.spinner("Entrenando red neuronal sobre la receta editada y transitorios de parada..."):
                real_X_csv, real_Y_csv, csv_nn_msg = parse_plant_csv_to_training_samples(
                    uploaded_csv=nn_plant_csv,
                    zone_temps=zone_temps_arr,
                    zone_lengths_m=zone_lengths,
                    speed_ms_default=speed_ms,
                    rec=receta_activa,
                    standby_drop_c=nn_standby_drop,
                    standby_floor_c=nn_standby_floor,
                    tau_chamber_min=nn_tau_min,
                )
                if csv_nn_msg:
                    st.info(csv_nn_msg)
                df_nn_stop, stop_summary, loss_hist, backend_txt = train_and_predict_stoppage_nn(
                    zone_temps=zone_temps_arr,
                    zone_lengths_m=zone_lengths,
                    speed_ms=speed_ms,
                    rec=receta_activa,
                    stop_duration_min=nn_stop_min,
                    standby_drop_c=nn_standby_drop,
                    standby_floor_c=nn_standby_floor,
                    tau_chamber_min=nn_tau_min,
                    epochs=nn_epochs,
                    num_stops=nn_num_stops,
                    run_between_min=nn_run_between,
                    tau_mult_per_zone=tau_mult_zones,
                    continue_training=nn_continue,
                    real_X=real_X_csv,
                    real_Y=real_Y_csv,
                )
                st.session_state["nn_stoppage_result"] = {
                    "df": df_nn_stop,
                    "summary": stop_summary,
                    "loss_hist": loss_hist,
                    "backend": backend_txt,
                    "recipe_name": receta_activa["name"],
                    "target_pu": float(receta_activa["setpoint_pu"]),
                    "stop_min": float(nn_stop_min),
                    "num_stops": int(nn_num_stops),
                    "run_between": float(nn_run_between),
                    "standby_floor": float(nn_standby_floor),
                    "standby_drop": float(nn_standby_drop),
                    "tau_min": float(nn_tau_min),
                    "zone_temps": zone_temps_arr.copy(),
                    "zone_lengths": zone_lengths.copy(),
                    "zone_roles": list(zone_roles),
                }

        if "nn_stoppage_result" not in st.session_state:
            st.info(
                "Edita tu receta arriba y abre la solapa **'🧠 Red Neuronal: Paradas y Standby (< 55 °C)'** "
                "en la barra lateral izquierda (o pulsa el botón aquí) para entrenar el modelo predictivo."
            )
            if st.button("Generar y Entrenar Red Neuronal Ahora", key="btn_train_nn_main"):
                with st.spinner("Entrenando red neuronal sobre la receta editada y transitorios de parada..."):
                    real_X_csv, real_Y_csv, csv_nn_msg = parse_plant_csv_to_training_samples(
                        uploaded_csv=nn_plant_csv,
                        zone_temps=zone_temps_arr,
                        zone_lengths_m=zone_lengths,
                        speed_ms_default=speed_ms,
                        rec=receta_activa,
                        standby_drop_c=nn_standby_drop,
                        standby_floor_c=nn_standby_floor,
                        tau_chamber_min=nn_tau_min,
                    )
                    if csv_nn_msg:
                        st.info(csv_nn_msg)
                    df_nn_stop, stop_summary, loss_hist, backend_txt = train_and_predict_stoppage_nn(
                        zone_temps=zone_temps_arr,
                        zone_lengths_m=zone_lengths,
                        speed_ms=speed_ms,
                        rec=receta_activa,
                        stop_duration_min=nn_stop_min,
                        standby_drop_c=nn_standby_drop,
                        standby_floor_c=nn_standby_floor,
                        tau_chamber_min=nn_tau_min,
                        epochs=nn_epochs,
                        num_stops=nn_num_stops,
                        run_between_min=nn_run_between,
                        tau_mult_per_zone=tau_mult_zones,
                        continue_training=nn_continue,
                        real_X=real_X_csv,
                        real_Y=real_Y_csv,
                    )
                    st.session_state["nn_stoppage_result"] = {
                        "df": df_nn_stop,
                        "summary": stop_summary,
                        "loss_hist": loss_hist,
                        "backend": backend_txt,
                        "recipe_name": receta_activa["name"],
                        "target_pu": float(receta_activa["setpoint_pu"]),
                        "stop_min": float(nn_stop_min),
                        "num_stops": int(nn_num_stops),
                        "run_between": float(nn_run_between),
                        "standby_floor": float(nn_standby_floor),
                        "standby_drop": float(nn_standby_drop),
                        "tau_min": float(nn_tau_min),
                        "zone_temps": zone_temps_arr.copy(),
                    "zone_lengths": zone_lengths.copy(),
                    "zone_roles": list(zone_roles),
                    }
                    st.rerun()
        else:
            res_nn = st.session_state["nn_stoppage_result"]
            df_nn_stop = res_nn["df"]
            stop_summary = res_nn["summary"]
            loss_hist = res_nn["loss_hist"]

            st.success(
                f"Modelo entrenado ({res_nn['backend']}) para **{res_nn['recipe_name']}** | "
                f"Parada: **{res_nn['stop_min']:.1f} min** | Standby techo: **< {res_nn['standby_floor']:.1f} °C** | "
                f"Loss final: `{loss_hist[-1]:.5f}`"
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "UPs Máx. Predichas (Peor Zona)",
                f"{df_nn_stop['UPs Predichas Red Neuronal'].max():.2f} UP",
                delta=f"Obj: {res_nn['target_pu']:.1f} UP",
            )
            m2.metric(
                "Ganancia Máx. por Gradiente",
                f"+{df_nn_stop['Delta UPs Red Neuronal'].max():.2f} UP",
                delta=f"τ cámara: {res_nn['tau_min']:.1f} min",
            )
            m3.metric(
                "Tramo Sobre-pasteurizado (> +15%)",
                f"{stop_summary['overpasteurized_pct']:.1f} %",
                delta="Riesgo calidad" if stop_summary["overpasteurized_pct"] > 15.0 else "Controlado",
                delta_color="inverse",
            )
            m4.metric(
                "Temp. Pico Máx. en Parada",
                f"{stop_summary['max_t_stop']:.2f} °C",
            )

            # Tabla comparativa de setpoints normales vs Standby (< 55 °C)
            st_targets = stop_summary["standby_targets"]
            z_orig = res_nn["zone_temps"]
            df_standby_tbl = pd.DataFrame(
                {
                    "Cámara": [f"Cámara {i + 1}" for i in range(len(z_orig))],
                    "Setpoint Operación (°C)": [round(float(v), 1) for v in z_orig],
                    "Consigna Standby (< 55 °C)": [round(float(v), 1) for v in st_targets],
                    "Reducción Aplicada (°C)": [round(float(a - b), 1) for a, b in zip(z_orig, st_targets)],
                }
            )
            with st.expander("Ver Consignas de Temperatura por Cámara en Estadio Standby (< 55 °C)", expanded=False):
                st.dataframe(df_standby_tbl, use_container_width=True, hide_index=True)

            n_st_res = int(res_nn.get("num_stops", 1))
            run_bt_res = float(res_nn.get("run_between", 0.0))
            if n_st_res > 1:
                st.caption(
                    f"Secuencia evaluada: **{n_st_res} paradas** de **{res_nn['stop_min'] / n_st_res:.1f} min c/u** "
                    f"con **{run_bt_res:.1f} min** de marcha intermedia vs. referencia de **1 parada única** de {res_nn['stop_min']:.1f} min."
                )
            fig_nn = build_stoppage_nn_chart(
                df_stop=df_nn_stop,
                target_pu=res_nn["target_pu"],
                recipe_name=res_nn["recipe_name"],
                stop_duration_min=res_nn["stop_min"],
                standby_floor_c=res_nn["standby_floor"],
                num_stops=n_st_res,
                run_between_min=run_bt_res,
            )
            st.plotly_chart(fig_nn, use_container_width=True)

            err_sum, df_z_err = compute_nn_error_metrics(
                df_stop=df_nn_stop,
                zone_lengths_m=res_nn.get("zone_lengths", zone_lengths),
                zone_roles=res_nn.get("zone_roles", zone_roles),
            )
            if err_sum:
                st.markdown("#### Métricas de Error de la Red Neuronal (vs. Referencia Física)")
                e1, e2, e3, e4, e5 = st.columns(5)
                e1.metric("MAE", f"{err_sum['mae']:.3f} UP")
                e2.metric("RMSE", f"{err_sum['rmse']:.3f} UP")
                e3.metric("MAPE", f"{err_sum['mape']:.1f} %")
                e4.metric(
                    "Sesgo (Bias)",
                    f"{err_sum['bias']:+.3f} UP",
                    delta="Sobreestima" if err_sum["bias"] > 0 else "Subestima",
                    delta_color="off",
                )
                e5.metric(
                    "Error Máx. por Zona",
                    f"{err_sum['max_err']:.3f} UP",
                    delta=err_sum["worst_zone"],
                    delta_color="off",
                )
            if not df_z_err.empty:
                with st.expander("Ver Error Detallado por Zona del Túnel (MAE, RMSE, MAPE, Bias y Máx.)", expanded=False):
                    st.dataframe(df_z_err, use_container_width=True, hide_index=True)

            dl_nn_csv = df_nn_stop.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Descargar Predicción NN de Parada y Standby (CSV)",
                data=dl_nn_csv,
                file_name="prediccion_nn_parada_standby.csv",
                mime="text/csv",
                key="dl_nn_stoppage_csv",
            )

            st.markdown("#### Grabar Receta Editada y Probada con Red Neuronal")
            g_col1, g_col2, g_col3 = st.columns([1.2, 2.6, 1.4])
            sugerido_nombre = f"{receta_activa.get('volume_ml', 500)}ml - {receta_activa['setpoint_pu']:.1f}PU (NN {res_nn['stop_min']:.0f}m)"
            with g_col1:
                nuevo_cod_rec = st.text_input(
                    "Código nueva receta",
                    value=f"NN-{receta_activa.get('product_no', '001')}",
                    key="input_nuevo_cod_receta_nn",
                )
            with g_col2:
                nuevo_nom_rec = st.text_input(
                    "Nombre de nueva receta",
                    value=sugerido_nombre,
                    key="input_nuevo_nom_receta_nn",
                )
            with g_col3:
                st.write("")
                st.write("")
                grabar_nn_clicked = st.button(
                    "Grabar Receta al Banco",
                    use_container_width=True,
                    key="btn_grabar_receta_nn",
                )
            if grabar_nn_clicked:
                ok_g, msg_g, added_dict = guardar_receta_editada_nn(
                    nombre_receta=nuevo_nom_rec,
                    codigo_receta=nuevo_cod_rec,
                    receta_activa=receta_activa,
                    zone_temps_arr=zone_temps_arr,
                    decks=decks,
                    nn_res=res_nn,
                )
                if ok_g:
                    st.session_state.custom_recipes_db = {
                        **st.session_state.get("custom_recipes_db", {}),
                        **added_dict,
                    }
                    st.success(msg_g)
                else:
                    st.warning(msg_g)



if __name__ == "__main__":
    main()
