from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


def normalizar_tablas_krones(
    tab_product: pd.DataFrame,
    ctrl_strategy: Optional[pd.DataFrame] = None,
    tab_dt_pu: Optional[pd.DataFrame] = None,
    tab_dt_bot: Optional[pd.DataFrame] = None,
    max_setpoint_zone: Optional[pd.DataFrame] = None,
    tab_dt_dv: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Normaliza las tablas de Krones corrigiendo:
    1) Alineación posicional 1..N en tablas auxiliares de receta (evita cruce de IDs como 16 vs 22 y 11 vs 34).
    2) Reasignación de bloques duplicados en CTRL_Strategy hacia los IDs faltantes de tabProduct.
    """
    n_recipes = len(tab_product)
    pos_ids = np.arange(1, n_recipes + 1, dtype=int)
    valid_ids = set(tab_product.iloc[:, 0].astype(int).tolist())

    out: Dict[str, pd.DataFrame] = {"tabProduct": tab_product.copy()}
    out["tabProduct"].iloc[:, 0] = pos_ids

    aux_map = {
        "tab_dT_dPU": tab_dt_pu,
        "tab_dT_dBOT": tab_dt_bot,
        "MaxSetpointTemperatureZone": max_setpoint_zone,
        "tab_dT_dv": tab_dt_dv,
    }
    for name, df_aux in aux_map.items():
        if df_aux is not None and len(df_aux) == n_recipes:
            fixed = df_aux.copy()
            fixed.iloc[:, 0] = pos_ids
            out[name] = fixed

    if ctrl_strategy is not None and len(ctrl_strategy) > 0:
        ctrl = ctrl_strategy.copy()
        ctrl.iloc[:, 0] = ctrl.iloc[:, 0].astype(int)
        if ctrl.shape[1] > 3:
            ctrl.iloc[:, 3] = ctrl.iloc[:, 3].astype(str).str.replace('"', "", regex=False).str.strip()

        present_ids = set(ctrl.iloc[:, 0].unique().tolist())
        missing_ids = sorted(valid_ids - present_ids)

        if missing_ids:
            ctrl["_grp"] = (ctrl.iloc[:, 0] != ctrl.iloc[:, 0].shift()).cumsum()
            counts = ctrl.groupby(ctrl.columns[0])["_grp"].nunique()
            dup_ids = set(counts[counts > 1].index.tolist())

            dup_groups: List[int] = []
            seen: set[int] = set()
            for grp_id, grp_df in ctrl.groupby("_grp", sort=False):
                rid = int(grp_df.iloc[0, 0])
                if rid in dup_ids:
                    if rid in seen:
                        dup_groups.append(int(grp_id))
                    seen.add(rid)

            for grp_id, new_rid in zip(dup_groups, missing_ids):
                ctrl.loc[ctrl["_grp"] == grp_id, ctrl.columns[0]] = int(new_rid)

            ctrl = ctrl.drop(columns=["_grp"]).reset_index(drop=True)

        out["CTRL_Strategy"] = ctrl

    return out


def construir_recipes_db_desde_krones(
    norm_tables: Dict[str, pd.DataFrame],
    fallback_recipes_db: dict,
    n_zones: int = 11,
) -> dict:
    """
    Convierte las tablas normalizadas de Krones a un diccionario compatible con RECIPES_DB
    sin alterar los cálculos ni las claves esperadas por la app.
    """
    tp = norm_tables.get("tabProduct")
    mtz = norm_tables.get("MaxSetpointTemperatureZone")
    ctrl_df = norm_tables.get("CTRL_Strategy")
    if tp is None or len(tp) == 0:
        return dict(fallback_recipes_db)

    merged_db = dict(fallback_recipes_db)
    for idx in range(len(tp)):
        rid = int(tp.iloc[idx, 0])
        pcode = str(tp.iloc[idx, 2]).zfill(3) if tp.shape[1] > 2 else f"{rid:03d}"
        rname = str(tp.iloc[idx, 1]).replace('"', "").strip() if tp.shape[1] > 1 else f"Receta {rid}"
        key = f"{pcode} - {rname}"

        vol_ml = 500
        for v in (330, 340, 354, 355, 410, 473, 500, 710, 740, 970, 975, 1000, 1200):
            if str(v) in rname:
                vol_ml = v
                break

        raw_z = []
        if mtz is not None and idx < len(mtz):
            raw_z = [float(x) for x in mtz.iloc[idx, 1:12] if pd.notna(x) and float(x) >= 0]

        z_sp, t_min, t_max, modes = proponer_temperaturas_camaras(
            max_zone_temps=raw_z,
            n_zones=n_zones,
            ctrl_df=ctrl_df,
            recipe_id=rid,
        )

        merged_db[key] = {
            "recipe_id": rid,
            "product_no": pcode,
            "name": rname,
            "volume_ml": vol_ml,
            "setpoint_pu": float(tp.iloc[idx, 3]) if tp.shape[1] > 3 else 12.0,
            "capacity_bph": int(float(tp.iloc[idx, 13])) if tp.shape[1] > 13 else 60000,
            "diameter_m": 0.066,
            "heat_capacity_jk": float(tp.iloc[idx, 35]) if tp.shape[1] > 35 and pd.notna(tp.iloc[idx, 35]) and float(tp.iloc[idx, 35]) > 0 else 2000.0,
            "avg_heat_up_coeff": float(tp.iloc[idx, 32]) if tp.shape[1] > 32 and pd.notna(tp.iloc[idx, 32]) and float(tp.iloc[idx, 32]) > 0 else 0.006,
            "avg_heat_down_coeff": float(tp.iloc[idx, 33]) if tp.shape[1] > 33 and pd.notna(tp.iloc[idx, 33]) and float(tp.iloc[idx, 33]) > 0 else 0.006,
            "infeed_temp_c": 4.5,
            "discharge_temp_c": float(tp.iloc[idx, 40]) if tp.shape[1] > 40 and pd.notna(tp.iloc[idx, 40]) and float(tp.iloc[idx, 40]) > 0 else 29.5,
            "min_temp_pu_pickup_c": float(tp.iloc[idx, 8]) if tp.shape[1] > 8 and pd.notna(tp.iloc[idx, 8]) and float(tp.iloc[idx, 8]) > 0 else 50.8,
            "past_par_x": float(tp.iloc[idx, 18]) if tp.shape[1] > 18 and pd.notna(tp.iloc[idx, 18]) and float(tp.iloc[idx, 18]) > 0 else 60.0,
            "past_par_z": float(tp.iloc[idx, 19]) if tp.shape[1] > 19 and pd.notna(tp.iloc[idx, 19]) and float(tp.iloc[idx, 19]) > 0 else 6.946803,
            "zone_setpoints_c": z_sp,
            "ctrl_min_temp_c": t_min,
            "ctrl_max_temp_c": t_max,
            "ctrl_modes": modes,
        }

    return merged_db


def cargar_fuente_krones_complemento(ruta_str: str, fallback_recipes_db: dict, n_zones: int = 11) -> dict:
    """
    Carga recetas desde un archivo .xlsx normalizado o carpeta con .txt de Krones y las
    combina/normaliza sin modificar los cálculos base.
    """
    merged = dict(fallback_recipes_db)
    for _, rec in merged.items():
        rid_guess = int(
            rec.get(
                "recipe_id",
                int(rec["product_no"]) if str(rec.get("product_no", "")).isdigit() else 0,
            )
        )
        prop_sp, t_min, t_max, modes = proponer_temperaturas_camaras(
            max_zone_temps=rec.get("zone_setpoints_c", []),
            n_zones=n_zones,
            ctrl_df=None,
            recipe_id=rid_guess,
            control_modes_str="+".join(rec.get("ctrl_modes", [])) if rec.get("ctrl_modes") else None,
        )
        rec["zone_setpoints_c"] = prop_sp
        rec["ctrl_min_temp_c"] = t_min
        rec["ctrl_max_temp_c"] = t_max
        rec["ctrl_modes"] = modes

    if not ruta_str:
        return merged
    p = Path(ruta_str)
    if not p.exists():
        return merged

    if p.is_file() and p.suffix.lower() == ".xlsx":
        xls = pd.ExcelFile(p)
        sheets = set(xls.sheet_names)
        df_mtz = pd.read_excel(xls, sheet_name="MaxTempZone_Limpio") if "MaxTempZone_Limpio" in sheets else None
        df_ctrl = pd.read_excel(xls, sheet_name="CTRL_Strategy_Limpio") if "CTRL_Strategy_Limpio" in sheets else None

        if "Recetas_Maestra" in sheets:
            df_m = pd.read_excel(xls, sheet_name="Recetas_Maestra")
            for idx, row in df_m.iterrows():
                rid = int(row.get("Recipe_ID", idx + 1)) if pd.notna(row.get("Recipe_ID", idx + 1)) else idx + 1
                pcode = str(row.get("Product_Code", f"{rid:03d}")).zfill(3)
                rname = str(row.get("Recipe_Name", "Receta")).strip()
                key = f"{pcode} - {rname}"

                raw_z = []
                if df_mtz is not None and idx < len(df_mtz):
                    raw_z = [float(x) for x in df_mtz.iloc[idx, 1:12] if pd.notna(x) and float(x) >= 0]
                if not raw_z:
                    z_cols = [f"Zone_{z}_MaxTemp_C" for z in range(1, 12) if f"Zone_{z}_MaxTemp_C" in df_m.columns]
                    raw_z = [float(row[c]) for c in z_cols if pd.notna(row[c]) and float(row[c]) >= 0]

                modes_str = str(row.get("Control_Modes", "")) if "Control_Modes" in df_m.columns else ""
                z_sp, t_min, t_max, modes = proponer_temperaturas_camaras(
                    max_zone_temps=raw_z,
                    n_zones=n_zones,
                    ctrl_df=df_ctrl,
                    recipe_id=rid,
                    control_modes_str=modes_str,
                )

                merged[key] = {
                    "recipe_id": rid,
                    "product_no": pcode,
                    "name": rname,
                    "volume_ml": int(row.get("Volume_ml", 500)) if pd.notna(row.get("Volume_ml", 500)) else 500,
                    "setpoint_pu": float(row.get("Target_PU", 12.0)),
                    "capacity_bph": int(float(row.get("Nominal_Speed_BPH", 60000))),
                    "diameter_m": 0.066,
                    "heat_capacity_jk": 2000.0,
                    "avg_heat_up_coeff": 0.006,
                    "avg_heat_down_coeff": 0.006,
                    "infeed_temp_c": 4.5,
                    "discharge_temp_c": 29.5,
                    "min_temp_pu_pickup_c": 50.8,
                    "past_par_x": 60.0,
                    "past_par_z": 6.946803,
                    "zone_setpoints_c": z_sp,
                    "ctrl_min_temp_c": t_min,
                    "ctrl_max_temp_c": t_max,
                    "ctrl_modes": modes,
                }
            return merged

    if p.is_dir() and (p / "tabProduct.txt").exists():
        norm = normalizar_tablas_krones(
            tab_product=pd.read_csv(p / "tabProduct.txt", sep=";", header=None),
            ctrl_strategy=pd.read_csv(p / "CTRL_Strategy.txt", sep=";", header=None) if (p / "CTRL_Strategy.txt").exists() else None,
            tab_dt_pu=pd.read_csv(p / "tab_dT_dPU.txt", sep=";", header=None) if (p / "tab_dT_dPU.txt").exists() else None,
            tab_dt_bot=pd.read_csv(p / "tab_dT_dBOT.txt", sep=";", header=None) if (p / "tab_dT_dBOT.txt").exists() else None,
            max_setpoint_zone=pd.read_csv(p / "MaxSetpointTemperatureZone.txt", sep=";", header=None) if (p / "MaxSetpointTemperatureZone.txt").exists() else None,
            tab_dt_dv=pd.read_csv(p / "tab_dT_dv.txt", sep=";", header=None) if (p / "tab_dT_dv.txt").exists() else None,
        )
        return construir_recipes_db_desde_krones(norm, merged, n_zones=n_zones)

    return merged


def verificar_pesos_pytorch(pth_path: str = "modelo_pasterutizador.pth") -> Optional[str]:
    """Verifica de forma segura si existe un archivo .pth de PyTorch sin alterar cálculos."""
    if not TORCH_AVAILABLE:
        return None
    p = Path(pth_path)
    if p.exists():
        try:
            _ = torch.load(p, map_location="cpu")
            return f"Pesos PyTorch detectados: {p.name}"
        except Exception as exc:
            return f"Aviso al inspeccionar {p.name}: {exc}"
    return None


def extraer_limites_ctrl_strategy(
    ctrl_df: Optional[pd.DataFrame],
    recipe_id: Optional[int] = None,
    control_modes_str: Optional[str] = None,
) -> tuple[float, float, List[str]]:
    """Obtiene límites operativos (T_min, T_max) y modos desde CTRL_Strategy."""
    t_min, t_max = 15.0, 68.0
    modes: List[str] = []

    if control_modes_str:
        modes.extend([m.strip().upper() for m in str(control_modes_str).split("+") if m.strip()])

    if ctrl_df is not None and len(ctrl_df) > 0:
        sub = ctrl_df
        if recipe_id is not None and len(ctrl_df.columns) > 0:
            try:
                matched = ctrl_df[ctrl_df.iloc[:, 0].astype(int) == int(recipe_id)]
                if len(matched) > 0:
                    sub = matched
            except Exception:
                pass

        for col in sub.columns[1:]:
            if pd.api.types.is_numeric_dtype(sub[col]):
                vals = pd.to_numeric(sub[col], errors="coerce").dropna()
                vals = vals[(vals > 0) & (vals < 120)]
                if len(vals) > 0:
                    t_min = min(t_min, float(vals.min()))
                    t_max = max(t_max, float(vals.max()))
            else:
                txt_vals = (
                    sub[col]
                    .astype(str)
                    .str.replace('"', "", regex=False)
                    .str.strip()
                    .str.upper()
                    .tolist()
                )
                for tv in txt_vals:
                    if any(k in tv for k in ("HEAT", "HOLD", "COOL", "PRE", "PASTEUR", "CALENT", "ENFR")):
                        modes.append(tv)

    modes_unique = list(dict.fromkeys(modes))
    if any("COOL" in m or "ENFR" in m for m in modes_unique):
        t_min = min(t_min, 16.0)
    if any("PASTEUR" in m or "HEAT" in m or "CALENT" in m for m in modes_unique):
        t_max = max(t_max, 65.0)

    t_min = round(max(10.0, min(t_min, 45.0)), 1)
    t_max = round(max(t_min + 5.0, min(t_max, 85.0)), 1)
    return t_min, t_max, modes_unique


def proponer_temperaturas_camaras(
    max_zone_temps: List[float],
    n_zones: int,
    ctrl_df: Optional[pd.DataFrame] = None,
    recipe_id: Optional[int] = None,
    control_modes_str: Optional[str] = None,
) -> tuple[List[float], float, float, List[str]]:
    """Propone temperaturas por cámara tomando MaxSetpointTemperatureZone y límites de CTRL_Strategy."""
    t_min, t_max, modes = extraer_limites_ctrl_strategy(
        ctrl_df=ctrl_df,
        recipe_id=recipe_id,
        control_modes_str=control_modes_str,
    )

    clean_vals = [float(x) for x in max_zone_temps if x is not None and pd.notna(x) and float(x) >= 0]
    if not clean_vals:
        base = np.linspace(min(30.0, t_max), min(63.0, t_max), max(1, n_zones // 2 + 1))
        cool = np.linspace(min(55.0, t_max), max(22.0, t_min), max(1, n_zones - len(base)))
        arr = np.concatenate([base, cool])[:n_zones]
        arr = np.pad(arr, (0, max(0, n_zones - len(arr))), constant_values=t_min)
    else:
        if len(clean_vals) == n_zones:
            arr = np.asarray(clean_vals, dtype=float)
        else:
            arr = np.interp(
                np.linspace(0.0, 1.0, n_zones),
                np.linspace(0.0, 1.0, len(clean_vals)),
                np.asarray(clean_vals, dtype=float),
            )

    propuesta = [round(float(np.clip(val, t_min, t_max)), 1) for val in arr]
    return propuesta, t_min, t_max, modes
