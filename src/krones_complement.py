from typing import List, Optional, Tuple
import numpy as np
import pandas as pd


def extraer_limites_ctrl_strategy(
    ctrl_df: Optional[pd.DataFrame],
    recipe_id: Optional[int] = None,
    control_modes_str: Optional[str] = None,
) -> Tuple[float, float, List[str]]:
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
) -> Tuple[List[float], float, float, List[str]]:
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
