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

        z_sp = [25.0] * n_zones
        if mtz is not None and idx < len(mtz):
            raw_z = [float(x) for x in mtz.iloc[idx, 1:12] if pd.notna(x) and float(x) >= 0]
            if raw_z:
                arr = np.interp(
                    np.linspace(0.0, 1.0, n_zones),
                    np.linspace(0.0, 1.0, len(raw_z)),
                    raw_z,
                )
                z_sp = [round(float(val), 1) for val in arr]

        merged_db[key] = {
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
        }

    return merged_db


def cargar_fuente_krones_complemento(ruta_str: str, fallback_recipes_db: dict, n_zones: int = 11) -> dict:
    """
    Carga recetas desde un archivo .xlsx normalizado o carpeta con .txt de Krones y las
    combina/normaliza sin modificar los cálculos base.
    """
    if not ruta_str:
        return dict(fallback_recipes_db)
    p = Path(ruta_str)
    if not p.exists():
        return dict(fallback_recipes_db)

    if p.is_file() and p.suffix.lower() == ".xlsx":
        xls = pd.ExcelFile(p)
        sheets = set(xls.sheet_names)
        if "Recetas_Maestra" in sheets:
            df_m = pd.read_excel(xls, sheet_name="Recetas_Maestra")
            merged = dict(fallback_recipes_db)
            for _, row in df_m.iterrows():
                pcode = str(row.get("Product_Code", "000")).zfill(3)
                rname = str(row.get("Recipe_Name", "Receta")).strip()
                key = f"{pcode} - {rname}"
                z_cols = [f"Zone_{z}_MaxTemp_C" for z in range(1, 12) if f"Zone_{z}_MaxTemp_C" in df_m.columns]
                raw_z = [float(row[c]) for c in z_cols if pd.notna(row[c]) and float(row[c]) >= 0]
                if raw_z:
                    z_sp = [
                        round(float(val), 1)
                        for val in np.interp(
                            np.linspace(0.0, 1.0, n_zones),
                            np.linspace(0.0, 1.0, len(raw_z)),
                            raw_z,
                        )
                    ]
                else:
                    z_sp = [25.0] * n_zones

                merged[key] = {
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
        return construir_recipes_db_desde_krones(norm, fallback_recipes_db, n_zones=n_zones)

    return dict(fallback_recipes_db)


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
