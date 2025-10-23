# preflight.py  — one-time helper to build preprocessing artifacts
import json, os, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

TRAIN_CSV = r"./data/final_wide_fixed.csv"
PREPROCESSOR_PATH = r"./outputs/preprocess.joblib"
META_PATH = r"./outputs/feature_meta.json"

TARGET_COLS = ["OS", "OS_event", "PFS", "PFS_event"]
ID_LIKE = ["PatientID", "patient_id", "pid"]

os.makedirs("./outputs", exist_ok=True)

df = pd.read_csv(TRAIN_CSV)

pid = next((c for c in ID_LIKE if c in df.columns), None)
targets_present = [c for c in TARGET_COLS if c in df.columns]
drop_cols = set(targets_present + ([pid] if pid else []))
feat_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

num_cols = [c for c in feat_df.columns if pd.api.types.is_numeric_dtype(feat_df[c])]
cat_cols = [c for c in feat_df.columns if c not in num_cols]

numeric = SimpleImputer(strategy="median")
cat_imp = SimpleImputer(strategy="most_frequent")
ct_base = ColumnTransformer(
    transformers=[
        ("num", numeric, num_cols),
        ("cat_imp", cat_imp, cat_cols),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)

ct_base.fit(df[num_cols + cat_cols])

oh = None
if len(cat_cols) > 0:
    import pandas as pd
    X_cat = ct_base.transform(df[num_cols + cat_cols])[:, len(num_cols):]
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(pd.DataFrame(X_cat, columns=cat_cols))

joblib.dump({"pre_base": ct_base, "onehot": oh}, PREPROCESSOR_PATH)
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump({"pid": pid, "targets": targets_present, "num_cols": num_cols, "cat_cols": cat_cols}, f, indent=2)

print("✅ Preprocessing artifacts written to ./outputs")
