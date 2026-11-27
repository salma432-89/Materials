"""Model training / prediction. No UI code. Metrics are always computed from data."""
import hashlib, datetime, numpy as np, pandas as pd, joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "TARGET_Percent_Volume_Change"
NUM = ["Initial_a_A","Initial_b_A","Initial_c_A","Initial_alpha_deg","Initial_beta_deg","Initial_gamma_deg",
       "Initial_Cell_Volume_A3","Initial_Volume_per_FU_A3","Initial_Sodium","Final_Sodium","Delta_Sodium"]
CAT = ["Material_Family","Anion_Category","Transition_Metal","Chemical_Composition_Initial",
       "Crystal_System_Initial","Space_Group_Initial","Volume_Basis_of_Target","Sodium_Process","Measurement_Class"]
EXCLUDED = ["Row_ID","Comparison_ID","Material_ID","Series_ID","DOI","Validity_Tier",TARGET]
EXAMPLE_TIER = "SYNTHETIC_EXAMPLE_NOT_EXPERIMENTAL"
MODEL_PATH = Path("models/model.joblib")

def _pipe(est, scale):
    num = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    pre = ColumnTransformer([("num", Pipeline([(f"s{i}", s) for i, s in enumerate(num)]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    return Pipeline([("pre", pre), ("model", est)])

def _models():
    return {"Random Forest": _pipe(RandomForestRegressor(n_estimators=300, random_state=42), False),
            "Extra Trees": _pipe(ExtraTreesRegressor(n_estimators=300, random_state=42), False),
            "Ridge Regression": _pipe(Ridge(alpha=1.0), True),
            "Gradient Boosting": _pipe(GradientBoostingRegressor(random_state=42), False)}

def prepare(df, include_examples=False):
    d = df.copy()
    for c in NUM + [TARGET]: d[c] = pd.to_numeric(d[c], errors="coerce")
    n0 = len(d); notes = []
    if not include_examples:
        k = (d["Validity_Tier"] == EXAMPLE_TIER).sum()
        if k: notes.append(f"{k} synthetic example rows excluded from training.")
        d = d[d["Validity_Tier"] != EXAMPLE_TIER]
    k = d[TARGET].isna().sum()
    if k: notes.append(f"{k} rows without a target value excluded.")
    d = d[d[TARGET].notna()]
    k = (d["Series_ID"].isna() | (d["Series_ID"].astype(str).str.strip() == "")).sum()
    if k: notes.append(f"{k} rows without Series_ID excluded (cannot be grouped).")
    d = d[~(d["Series_ID"].isna() | (d["Series_ID"].astype(str).str.strip() == ""))]
    return d, notes

def train(df, include_examples=False):
    d, notes = prepare(df, include_examples)
    n, groups = len(d), d["Series_ID"].astype(str).values
    ng = len(set(groups))
    if ng < 3: raise ValueError(f"Only {ng} Series_ID groups with usable targets; at least 3 are needed for grouped validation.")
    warnings = list(notes)
    if ng < 10 or n < 30:
        warnings.append(f"Small dataset ({n} records, {ng} series). Validation estimates are highly uncertain and must not be read as evidence of reliability.")
    X, y = d[NUM + CAT], d[TARGET].values
    folds = list(GroupKFold(n_splits=min(5, ng)).split(X, y, groups))
    results, oof_store = {}, {}
    for name, p in _models().items():
        oof = np.full(len(y), np.nan)
        for tr, te in folds:
            p.fit(X.iloc[tr], y[tr]); oof[te] = p.predict(X.iloc[te])
        results[name] = {"MAE": float(mean_absolute_error(y, oof)),
                         "RMSE": float(np.sqrt(mean_squared_error(y, oof))),
                         "R2": float(r2_score(y, oof)) if n > 1 else None,
                         "n_train_records": int(n), "n_validation_groups": int(ng), "n_folds": len(folds)}
        oof_store[name] = oof.tolist()
    best = min(results, key=lambda k: results[k]["RMSE"])
    base = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    if results[best]["RMSE"] >= base:
        warnings.append("Best model does not beat predicting the mean (RMSE baseline); predictions are not informative.")
    final = _models()[best].fit(X, y)
    imp = None
    m = final.named_steps["model"]
    if hasattr(m, "feature_importances_"):
        names = final.named_steps["pre"].get_feature_names_out(); agg = {}
        for nm, v in zip(names, m.feature_importances_):
            col = nm[5:] if nm.startswith("num__") else next((c for c in CAT if nm[5:].startswith(c)), nm)
            agg[col] = agg.get(col, 0) + float(v)
        imp = dict(sorted(agg.items(), key=lambda kv: -kv[1]))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    version = f"{stamp}-{hashlib.sha1(pd.util.hash_pandas_object(d[NUM+CAT+[TARGET]], index=False).values.tobytes()).hexdigest()[:8]}"
    meta = {"version": version, "trained_at": datetime.datetime.now().isoformat(timespec="seconds"), "best_model": best,
            "results": results, "baseline_rmse_mean_predictor": base, "warnings": warnings, "importance": imp,
            "ranges": {c: [float(d[c].min()), float(d[c].max())] for c in NUM if d[c].notna().any()},
            "categories": {c: sorted(d[c].dropna().astype(str).unique().tolist()) for c in CAT},
            "oof": {"y": y.tolist(), "pred": oof_store[best], "series": groups.tolist(), "model": best},
            "include_examples": include_examples}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "meta": meta}, MODEL_PATH)
    return meta

def load():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

def predict(inp):
    bundle = load()
    if bundle is None: raise ValueError("No trained model. Train a model first.")
    meta = bundle["meta"]; row = {c: inp.get(c) for c in NUM + CAT}
    errs, warns = [], []
    for c in ["Initial_Sodium", "Final_Sodium"]:
        if row[c] in (None, ""): errs.append(f"{c} is required.")
    for c in NUM:
        if row[c] in (None, ""): row[c] = np.nan
        else:
            try: row[c] = float(row[c])
            except ValueError: errs.append(f"{c} is not numeric.")
    if errs: return {"errors": errs}
    row["Delta_Sodium"] = row["Final_Sodium"] - row["Initial_Sodium"]
    row["Sodium_Process"] = "Extraction" if row["Delta_Sodium"] < 0 else "Insertion" if row["Delta_Sodium"] > 0 else None
    for c in NUM:
        if c in meta["ranges"] and not np.isnan(row[c]):
            lo, hi = meta["ranges"][c]
            if not lo <= row[c] <= hi: warns.append(f"{c}={row[c]:g} is outside the training range [{lo:g}, {hi:g}]; extrapolation is unreliable.")
        elif np.isnan(row[c]) and c not in ("Delta_Sodium",): warns.append(f"{c} missing; median of training data was used internally.")
    for c in CAT:
        if row[c] in (None, ""): row[c] = None; warns.append(f"{c} missing; treated as 'missing'.")
        elif str(row[c]) not in meta["categories"][c] and c != "Sodium_Process":
            warns.append(f"{c}='{row[c]}' was not seen in training.")
    pred = float(bundle["pipeline"].predict(pd.DataFrame([row])[NUM + CAT])[0])
    r = meta["results"][meta["best_model"]]
    return {"prediction": pred, "delta_sodium": row["Delta_Sodium"], "warnings": warns, "model": meta["best_model"],
            "model_version": meta["version"], "validation": r, "importance": meta["importance"],
            "direction": "expansion" if pred > 0 else "contraction" if pred < 0 else "no change"}
