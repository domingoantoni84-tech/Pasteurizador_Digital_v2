def cargar_fuente_krones_complemento(ruta_str: str, fallback_recipes_db: dict, n_zones: int = 11) -> dict:
    if not ruta_str:
        ruta_str = "krones_recetas_pasteurizador_normalizado.xlsx" if Path("krones_recetas_pasteurizador_normalizado.xlsx").exists() else ""
    if not ruta_str:
        return dict(fallback_recipes_db)

    p = Path(ruta_str)
    if not p.exists():
        return dict(fallback_recipes_db)

    if p.is_file() and p.suffix.lower() == ".xlsx":
        xls = pd.ExcelFile(p)
        sheets = set(xls.sheet_names)
        if "Recetas_Maestra" in sheets:
            df_m = pd.read_excel(xls, sheet_name="Recetas_Maestra", dtype={"Product_Code": str})
            df_mtz = pd.read_excel(xls, sheet_name="MaxTempZone_Limpio") if "MaxTempZone_Limpio" in sheets else None
            df_ctrl = pd.read_excel(xls, sheet_name="CTRL_Strategy_Limpio") if "CTRL_Strategy_Limpio" in sheets else None

            recetas_excel = {}
            for idx, row in df_m.iterrows():
                raw_code = str(row.get("Product_Code", "")).strip()
                if not raw_code or raw_code.lower() == "nan":
                    raw_code = f"{idx + 1:03d}"
                pcode = raw_code.zfill(3) if raw_code.isdigit() else raw_code

                rname = str(row.get("Recipe_Name", "")).strip()
                if not rname or rname.lower() == "nan":
                    continue

                key = f"{pcode} - {rname}"

                vol_val = pd.to_numeric(row.get("Volume_ml", 500), errors="coerce")
                vol_ml = int(vol_val) if pd.notna(vol_val) and vol_val > 0 else 500

                pu_val = pd.to_numeric(row.get("Target_PU", 12.0), errors="coerce")
                target_pu = float(pu_val) if pd.notna(pu_val) else 12.0

                spd_val = pd.to_numeric(row.get("Nominal_Speed_BPH", 60000), errors="coerce")
                cap_bph = int(round(float(spd_val))) if pd.notna(spd_val) and spd_val >= 0 else 60000

                raw_z = []
                if df_mtz is not None and idx < len(df_mtz):
                    z_nums = pd.to_numeric(df_mtz.iloc[idx, 1:12], errors="coerce")
                    raw_z = [float(x) for x in z_nums if pd.notna(x) and float(x) >= 0]
                if not raw_z:
                    z_cols = [f"Zone_{z}_MaxTemp_C" for z in range(1, 12) if f"Zone_{z}_MaxTemp_C" in df_m.columns]
                    for c in z_cols:
                        v_num = pd.to_numeric(row[c], errors="coerce")
                        if pd.notna(v_num) and float(v_num) >= 0:
                            raw_z.append(float(v_num))

                modes_str = str(row.get("Control_Modes", "")) if "Control_Modes" in df_m.columns else ""
                rid_num = int(pcode) if pcode.isdigit() else (idx + 1)
                z_sp, t_min, t_max, modes = proponer_temperaturas_camaras(
                    max_zone_temps=raw_z,
                    n_zones=n_zones,
                    ctrl_df=df_ctrl,
                    recipe_id=rid_num,
                    control_modes_str=modes_str,
                )

                recetas_excel[key] = {
                    "recipe_id": rid_num,
                    "product_no": pcode,
                    "name": rname,
                    "volume_ml": vol_ml,
                    "setpoint_pu": target_pu,
                    "capacity_bph": cap_bph,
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

            if recetas_excel:
                return recetas_excel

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
