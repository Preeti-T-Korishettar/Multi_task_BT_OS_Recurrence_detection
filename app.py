import os
import json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, redirect, url_for, flash

# --- Torch + model loading ---
import torch
import importlib.util
from pathlib import Path

# ---------- Configuration ----------
APP_TITLE = "GBM Prognosis — OS/PFS Risk"
BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"

MODEL_WEIGHTS_PATH = OUTPUTS_DIR / "multitask_cox_model.pt"
PREPROCESS_PATH    = OUTPUTS_DIR / "preprocess.joblib"
FEATURE_META_PATH  = OUTPUTS_DIR / "feature_meta.json"   # optional

# ---------- Feature order ----------
FALLBACK_FEATURE_ORDER = [
    "Days from earliest imaging to surgery ",
    "Age",
    "Preoperative KPS",
    "WHO grade",
    "Preoperative  contrast enhancing tumor volume (cm3)",
    "Postoperative contrast enhancing residual tumor (cm3)",
    "Preoperative T2/FLAIR abnormality  (cm3) ",
    "Postoperative T2/FLAIR abmnormality (cm3)",
    "Extent of resection [EOR]  %",
    "Postoperative KPS",
    "volume_cc_tp0",
    "volume_cc_tp1",
    "volume_cc_tp2",
    "mean_intensity_tp0",
    "mean_intensity_tp1",
    "mean_intensity_tp2",
    "std_intensity_tp0",
    "std_intensity_tp1",
    "std_intensity_tp2",
    "max_intensity_tp0",
    "max_intensity_tp1",
    "max_intensity_tp2",
    "num_components_tp0",
    "num_components_tp1",
    "num_components_tp2",
    "volume_pct_change_tp1_vs_tp0",
    "volume_pct_change_tp2_vs_tp0",
]

# ---------- Labels ----------
LABELS = {
    "Days from earliest imaging to surgery ": "Days from earliest imaging to surgery",
    "Age": "Age (years)",
    "Preoperative KPS": "Preoperative KPS",
    "WHO grade": "WHO grade",
    "Preoperative  contrast enhancing tumor volume (cm3)": "Preop CE tumor volume (cm³)",
    "Postoperative contrast enhancing residual tumor (cm3)": "Postop CE residual tumor (cm³)",
    "Preoperative T2/FLAIR abnormality  (cm3) ": "Preop T2/FLAIR abnormality (cm³)",
    "Postoperative T2/FLAIR abmnormality (cm3)": "Postop T2/FLAIR abnormality (cm³)",
    "Extent of resection [EOR]  %": "Extent of resection (EOR, %)",
    "Postoperative KPS": "Postoperative KPS",
    "volume_cc_tp0": "Tumor volume (tp0, cm³)",
    "volume_cc_tp1": "Tumor volume (tp1, cm³)",
    "volume_cc_tp2": "Tumor volume (tp2, cm³)",
    "mean_intensity_tp0": "Mean intensity (tp0)",
    "mean_intensity_tp1": "Mean intensity (tp1)",
    "mean_intensity_tp2": "Mean intensity (tp2)",
    "std_intensity_tp0": "Std. intensity (tp0)",
    "std_intensity_tp1": "Std. intensity (tp1)",
    "std_intensity_tp2": "Std. intensity (tp2)",
    "max_intensity_tp0": "Max intensity (tp0)",
    "max_intensity_tp1": "Max intensity (tp1)",
    "max_intensity_tp2": "Max intensity (tp2)",
    "num_components_tp0": "Components (tp0)",
    "num_components_tp1": "Components (tp1)",
    "num_components_tp2": "Components (tp2)",
    "volume_pct_change_tp1_vs_tp0": "% change volume tp1 vs tp0",
    "volume_pct_change_tp2_vs_tp0": "% change volume tp2 vs tp0",
}

# ---------- Flask app ----------
app = Flask(__name__)
app.secret_key = "dev-secret"

# ---------- Load preprocessor ----------
if not PREPROCESS_PATH.exists():
    raise FileNotFoundError(f"Missing preprocessor at {PREPROCESS_PATH}")
PREPROCESSOR = joblib.load(PREPROCESS_PATH)

# ---------- Load feature order ----------
if FEATURE_META_PATH.exists():
    try:
        meta = json.loads(FEATURE_META_PATH.read_text(encoding="utf-8"))
        FEATURE_ORDER = meta.get("feature_order", FALLBACK_FEATURE_ORDER)
    except Exception:
        FEATURE_ORDER = FALLBACK_FEATURE_ORDER
else:
    FEATURE_ORDER = FALLBACK_FEATURE_ORDER

# ---------- Load model ----------
def import_model_class_from_src():
    src_path = BASE_DIR / "src" / "multitask_survival.py"
    if not src_path.exists():
        return None, None
    spec = importlib.util.spec_from_file_location("multitask_survival", str(src_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore
    cls = getattr(module, "MultiTaskCoxModel", None)
    return module, cls

def build_model_instance(input_dim: int):
    module, model_cls = import_model_class_from_src()
    if model_cls is None:
        return None
    model = model_cls(input_dim=input_dim)
    return model

def load_model():
    if not MODEL_WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing model weights at {MODEL_WEIGHTS_PATH}")
    try:
        jit_model = torch.jit.load(str(MODEL_WEIGHTS_PATH), map_location="cpu")
        jit_model.eval()
        return jit_model, "jit"
    except Exception:
        pass
    model = build_model_instance(input_dim=len(FEATURE_ORDER))
    if model is None:
        raise RuntimeError("Could not import model class from src/multitask_survival.py.")
    state = torch.load(str(MODEL_WEIGHTS_PATH), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    elif isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model, "state_dict"

MODEL, MODEL_KIND = load_model()

# ---------- Helpers ----------
def make_feature_frame(form_data: dict) -> pd.DataFrame:
    row = []
    for feat in FEATURE_ORDER:
        raw_val = form_data.get(feat)
        if raw_val is None or str(raw_val).strip() == "":
            row.append(np.nan)
        else:
            try:
                row.append(float(raw_val))
            except ValueError:
                row.append(np.nan)
    df = pd.DataFrame([row], columns=FEATURE_ORDER)
    return df

@torch.no_grad()
def predict_hazards(x_numpy: np.ndarray):
    x_tensor = torch.from_numpy(x_numpy.astype(np.float32))
    out = MODEL(x_tensor)
    if isinstance(out, (list, tuple)) and len(out) == 2:
        os_h, pfs_h = out
        os_h = os_h.squeeze().item()
        pfs_h = pfs_h.squeeze().item()
    elif isinstance(out, dict) and "os" in out and "pfs" in out:
        os_h = float(out["os"].squeeze().item())
        pfs_h = float(out["pfs"].squeeze().item())
    else:
        arr = out.squeeze().cpu().numpy()
        os_h, pfs_h = float(arr[..., 0]), float(arr[..., 1])
    return os_h, pfs_h

# ---------- Routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        form_vals = {feat: request.form.get(feat) for feat in FEATURE_ORDER}
        df = make_feature_frame(form_vals)

        # ----- ✅ Fill missing columns so preprocessor doesn't break -----
        if isinstance(PREPROCESSOR, dict):
            # combine expected feature names from both numeric and categorical preprocessors
            expected_cols = []
            if hasattr(PREPROCESSOR.get("pre_base", None), "feature_names_in_"):
                expected_cols.extend(list(PREPROCESSOR["pre_base"].feature_names_in_))
            if hasattr(PREPROCESSOR.get("onehot", None), "feature_names_in_"):
                expected_cols.extend(list(PREPROCESSOR["onehot"].feature_names_in_))

            # add any missing columns with NaN (so transform won't fail)
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = np.nan

            # 🔁 reorder columns exactly as during preprocessor fitting
            df = df.reindex(columns=expected_cols)
        # ----------------------------------------------------------------

        # ----- ✅ Dict-aware preprocessing (for pre_base + onehot) -----
        try:
            if isinstance(PREPROCESSOR, dict):
                if "pre_base" in PREPROCESSOR and "onehot" in PREPROCESSOR:
                    x_num = PREPROCESSOR["pre_base"].transform(df)
                    x_cat = PREPROCESSOR["onehot"].transform(df)
                    x = np.concatenate([x_num, x_cat], axis=1)
                elif "pre_base" in PREPROCESSOR:
                    x = PREPROCESSOR["pre_base"].transform(df)
                elif "onehot" in PREPROCESSOR:
                    x = PREPROCESSOR["onehot"].transform(df)
                else:
                    raise ValueError("Preprocessor dict has no recognized keys ('pre_base', 'onehot').")
            else:
                x = PREPROCESSOR.transform(df)
        except Exception as e:
            flash(f"Preprocessing failed: {e}", "danger")
            return redirect(url_for("index"))
        # ---------------------------------------------------------------

        try:
            os_log_h, pfs_log_h = predict_hazards(x)
        except Exception as e:
            flash(f"Model inference failed: {e}", "danger")
            return redirect(url_for("index"))

        os_risk  = float(np.exp(os_log_h))
        pfs_risk = float(np.exp(pfs_log_h))

        return render_template(
            "result.html",
            title=APP_TITLE,
            os_risk=os_risk,
            pfs_risk=pfs_risk,
            form_vals=form_vals,
            labels=LABELS,
        )

    return render_template("index.html", title=APP_TITLE, feature_order=FEATURE_ORDER, labels=LABELS)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
