"""FastAPI backend: schema, validation, import, CRUD, training, prediction, export."""
import io, re, json, datetime
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
import ml

SCHEMA = ["Row_ID","Comparison_ID","Material_ID","Series_ID","Material_Family","Anion_Category","Transition_Metal",
 "Chemical_Composition_Initial","Crystal_System_Initial","Space_Group_Initial","Initial_a_A","Initial_b_A","Initial_c_A",
 "Initial_alpha_deg","Initial_beta_deg","Initial_gamma_deg","Initial_Cell_Volume_A3","Initial_Volume_per_FU_A3",
 "Volume_Basis_of_Target","Initial_Sodium","Final_Sodium","Delta_Sodium","Sodium_Process","Measurement_Class",
 "Validity_Tier","TARGET_Percent_Volume_Change","DOI"]
NUMERIC = ml.NUM + [ml.TARGET]
STORE = Path("data/dataset.csv"); STORE.parent.mkdir(exist_ok=True)
app = FastAPI(title="Na-Ion Phosphate Cathode Volume Change Predictor")
state = {"df": pd.read_csv(STORE, dtype=str) if STORE.exists() else pd.DataFrame(columns=SCHEMA),
         "staged": None, "history": []}

def save(): state["df"].to_csv(STORE, index=False)
def norm(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())

def validate(df):
    """Returns (clean_df, issues, rejected_idx, corrected). Nothing is dropped silently."""
    df = df.copy(); issues = []; rejected = set(); corrected = []
    for i, r in df.iterrows():
        def add(kind, col, msg, reject=False):
            issues.append({"row": int(i) + 2, "Row_ID": r.get("Row_ID"), "type": kind, "column": col, "message": msg})
            if reject: rejected.add(i)
        for c in NUMERIC:
            v = r.get(c)
            if pd.notna(v) and str(v).strip() != "":
                try: float(v)
                except ValueError: add("invalid_number", c, f"'{v}' is not numeric", True)
        if pd.isna(r.get(ml.TARGET)) or str(r.get(ml.TARGET)).strip() == "": add("missing_target", ml.TARGET, "target missing (kept, not trainable)")
        for c in ["Series_ID","Initial_Sodium","Final_Sodium","Transition_Metal"]:
            if pd.isna(r.get(c)) or str(r.get(c)).strip() == "": add("missing_value", c, "value missing")
        try:
            a, b = float(r["Initial_Sodium"]), float(r["Final_Sodium"]); exp = b - a
            d = r.get("Delta_Sodium")
            if pd.isna(d) or str(d).strip() == "":
                df.at[i, "Delta_Sodium"] = f"{exp:.6g}"; corrected.append({"row": int(i)+2, "column": "Delta_Sodium", "to": exp, "reason": "calculated"})
            elif abs(float(d) - exp) > 1e-6:
                add("inconsistent_sodium", "Delta_Sodium", f"{d} != Final - Initial ({exp:g}); corrected")
                corrected.append({"row": int(i)+2, "column": "Delta_Sodium", "from": d, "to": exp, "reason": "recalculated"}); df.at[i, "Delta_Sodium"] = f"{exp:.6g}"
            sp = str(r.get("Sodium_Process") or "").lower()
            if sp and ((exp < 0 and "extract" not in sp) or (exp > 0 and "insert" not in sp)):
                add("inconsistent_process", "Sodium_Process", f"'{r.get('Sodium_Process')}' conflicts with Delta_Sodium={exp:g}")
        except (ValueError, TypeError): pass
    dup = df.duplicated(subset=[c for c in SCHEMA if c != "Row_ID"], keep="first")
    for i in df.index[dup]:
        issues.append({"row": int(i)+2, "Row_ID": df.at[i, "Row_ID"], "type": "duplicate", "column": "(all)", "message": "identical to an earlier record"}); rejected.add(i)
    return df, issues, rejected, corrected

@app.get("/api/schema")
def schema(): return {"columns": SCHEMA, "numeric": NUMERIC, "excluded_features": ml.EXCLUDED}

@app.get("/api/template")
def template(): return Response(",".join(SCHEMA) + "\n", media_type="text/csv", headers={"Content-Disposition": "attachment; filename=template.csv"})

@app.get("/api/sample")
def sample():
    T = ml.EXAMPLE_TIER; rows = []
    for k, (ser, tm, ina, fin, vol) in enumerate([("EX-S1","Fe",1,0,-8.0),("EX-S1","Fe",1,0.5,-4.0),("EX-S2","Mn",2,1,-3.0),("EX-S2","Mn",2,0,-6.5),
                                               ("EX-S3","V",3,1,-4.0),("EX-S3","V",3,2,-2.0)]):
        rows.append({"Row_ID": f"EXAMPLE-{k+1}", "Series_ID": ser, "Material_ID": f"EXAMPLE-MAT-{ser}", "Material_Family": "Example family",
          "Transition_Metal": tm, "Initial_Sodium": ina, "Final_Sodium": fin, "Delta_Sodium": fin-ina, "Sodium_Process": "Extraction" if fin<ina else "Insertion",
          "Validity_Tier": T, "TARGET_Percent_Volume_Change": vol, "DOI": "NONE - synthetic placeholder, not an experimental observation"})
    return Response(pd.DataFrame(rows).reindex(columns=SCHEMA).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=sample_SYNTHETIC.csv"})

def read_upload(name, raw):
    return pd.read_excel(io.BytesIO(raw), dtype=str) if name.lower().endswith(("xlsx","xls")) else pd.read_csv(io.BytesIO(raw), dtype=str)

@app.post("/api/stage")
async def stage(file: UploadFile = File(...)):
    try: df = read_upload(file.filename, await file.read())
    except Exception as e: raise HTTPException(400, f"Cannot read file: {e}")
    state["staged"] = df
    lookup = {norm(c): c for c in SCHEMA}
    sugg = {c: lookup.get(norm(c)) for c in df.columns}
    return {"columns": list(df.columns), "suggested_mapping": sugg, "n_rows": len(df),
            "exact_match": all(c in SCHEMA for c in df.columns), "missing_schema_columns": [c for c in SCHEMA if c not in df.columns],
            "preview": json.loads(df.head(10).to_json(orient="records"))}

@app.post("/api/import")
def import_(body: dict = Body(...)):
    df = state["staged"]
    if df is None: raise HTTPException(400, "No staged file.")
    mapping = body.get("mapping", {}); df = df.rename(columns={k: v for k, v in mapping.items() if v})
    unmapped = [c for c in df.columns if c not in SCHEMA]
    df = df.reindex(columns=SCHEMA + unmapped)  # unmapped columns are kept, not discarded
    clean, issues, rej, corr = validate(df)
    existing = set(state["df"]["Row_ID"].dropna()) if len(state["df"]) else set()
    for i in clean.index:
        if body.get("mode") == "append" and clean.at[i, "Row_ID"] in existing and pd.notna(clean.at[i, "Row_ID"]):
            issues.append({"row": int(i)+2, "Row_ID": clean.at[i,"Row_ID"], "type": "duplicate", "column": "Row_ID", "message": "Row_ID already in dataset"}); rej.add(i)
    ok = clean.drop(index=list(rej)); report = {"imported": len(ok), "rejected": len(rej), "corrected": corr, "issues": issues,
        "rejected_rows": json.loads(clean.loc[list(rej)].to_json(orient="records")), "extra_columns_kept": unmapped, "committed": bool(body.get("commit"))}
    if body.get("commit"):
        ok = ok.copy(); n = len(state["df"])
        for j, i in enumerate(ok.index):
            if pd.isna(ok.at[i, "Row_ID"]): ok.at[i, "Row_ID"] = f"ROW-{n+j+1}"
        state["df"] = pd.concat([state["df"], ok], ignore_index=True) if body.get("mode") == "append" else ok.reset_index(drop=True)
        save()
    return report

@app.get("/api/records")
def records(): return json.loads(state["df"].to_json(orient="records"))

@app.post("/api/records")
def add_record(rec: dict = Body(...)):
    df = pd.DataFrame([{c: (None if rec.get(c) in ("", None) else str(rec[c])) for c in SCHEMA}])
    if pd.isna(df.at[0, "Row_ID"]): df.at[0, "Row_ID"] = f"ROW-{len(state['df'])+1}-{datetime.datetime.now():%H%M%S}"
    clean, issues, rej, corr = validate(df)
    if any(i["type"] in ("invalid_number", "duplicate") for i in issues): return {"saved": False, "issues": issues}
    rid = clean.at[0, "Row_ID"]; state["df"] = pd.concat([state["df"][state["df"]["Row_ID"] != rid], clean], ignore_index=True); save()
    return {"saved": True, "issues": issues, "corrected": corr, "Row_ID": rid}

@app.delete("/api/records/{rid}")
def delete(rid: str):
    state["df"] = state["df"][state["df"]["Row_ID"] != rid]; save(); return {"deleted": rid}

@app.get("/api/validate_current")
def validate_current():
    _, issues, _, corr = validate(state["df"]); return {"issues": issues, "n_records": len(state["df"])}

@app.post("/api/train")
def train(body: dict = Body(default={})):
    try: return ml.train(state["df"], bool(body.get("include_examples")))
    except ValueError as e: raise HTTPException(400, str(e))

@app.get("/api/model")
def model():
    b = ml.load(); return b["meta"] if b else None

@app.post("/api/predict")
def predict(inp: dict = Body(...)):
    try: res = ml.predict(inp)
    except ValueError as e: raise HTTPException(400, str(e))
    if "prediction" in res:
        state["history"].append({"time": datetime.datetime.now().isoformat(timespec="seconds"), **{k: inp.get(k) for k in ["Material_Family","Transition_Metal","Chemical_Composition_Initial","Initial_Sodium","Final_Sodium"]},
            "Predicted_Percent_Volume_Change": res["prediction"], "Model": res["model"], "Model_Version": res["model_version"], "Warnings": "; ".join(res["warnings"])})
    return res

@app.get("/api/history")
def history(): return state["history"]

@app.get("/api/export/{kind}")
def export(kind: str):
    stamp = datetime.date.today().isoformat(); meta = (ml.load() or {}).get("meta", {})
    if kind == "dataset.csv": return Response(state["df"].to_csv(index=False), media_type="text/csv")
    if kind == "dataset.xlsx":
        b = io.BytesIO(); state["df"].to_excel(b, index=False, sheet_name="Final Machine-Learning Dataset"); return Response(b.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if kind == "predictions.csv": return Response(pd.DataFrame(state["history"]).to_csv(index=False), media_type="text/csv")
    if kind == "evaluation.json":
        m = {k: v for k, v in meta.items() if k != "oof"}; m["analysis_date"] = stamp; return Response(json.dumps(m, indent=2), media_type="application/json")
    raise HTTPException(404)

@app.get("/")
def index(): return FileResponse("static/index.html")
app.mount("/static", StaticFiles(directory="static"), name="static")
