#!/usr/bin/env python3
# src/merge_features_metadata.py
"""
Merge features_basic.csv (long) with metadata.csv (patient-level) and produce:
 - final_long.csv : one row per (patient, timepoint) including clinical columns + modality path for that timepoint
 - final_wide.csv : one row per patient with features pivoted per timepoint (volume_cc_tp0, mean_intensity_tp0, ...)
Also computes simple delta features (volume change vs tp0).
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np

def find_patient_id_col(df):
    # common candidates
    for c in df.columns:
        key = c.strip().lower().replace('-', ' ').replace('_',' ')
        if key in ("patient id", "patient", "patient_id", "patientid"):
            return c
    # fallback: look for a column containing "patient"
    for c in df.columns:
        if "patient" in c.lower():
            return c
    # otherwise return the first column (last resort)
    return df.columns[0]

def pivot_features_wide(feats_df):
    """Pivot long features to wide format: metric -> metric_tpX"""
    df = feats_df.copy()
    # ensure timepoint is string (so columns are tp keys)
    df['timepoint'] = df['timepoint'].astype(str)
    # pivot
    pivot = df.pivot(index='patient_id', columns='timepoint')
    # flatten multiindex columns
    pivot.columns = [f"{metric}_tp{tp}" for metric, tp in pivot.columns]
    pivot = pivot.reset_index()
    return pivot

def add_timepoint_paths(merged_long, metadata_df, meta_pid_col, modalities=None):
    """For each merged_long row, add modality_path columns extracted from metadata columns for that patient's timepoint."""
    if modalities is None:
        modalities = ['t1','t1ce','t2','flair','adc','segment']

    # lower-case column map for safe lookup
    meta_cols = {c.lower(): c for c in metadata_df.columns}

    # function to safely fetch metadata column value for given modality and timepoint
    def get_modality_path(row, mod):
        tp = str(row['timepoint'])
        colname = f"{mod}_tp{tp}"
        # case-insensitive check
        if colname.lower() in meta_cols:
            real_col = meta_cols[colname.lower()]
            return row.get(real_col) if real_col in row else None
        # else return None
        return None

    # apply for each modality
    for mod in modalities:
        merged_long[f"{mod}_path"] = merged_long.apply(lambda r: get_modality_path(r, mod), axis=1)

    return merged_long

def compute_delta_features(wide_df):
    """Compute percent change of volume relative to tp0 (tp1 and tp2 vs tp0)"""
    df = wide_df.copy()
    # only compute if volume_cc_tp0 exists
    if 'volume_cc_tp0' not in df.columns:
        return df

    for tp in ['1','2']:
        col_tp = f'volume_cc_tp{tp}'
        out_col = f'volume_pct_change_tp{tp}_vs_tp0'
        if col_tp in df.columns:
            base = df['volume_cc_tp0']
            target = df[col_tp]
            # percent change; handle zeros and NaN
            with np.errstate(divide='ignore', invalid='ignore'):
                pct = (target - base) / base.replace({0: np.nan})
            df[out_col] = pct
        else:
            df[out_col] = np.nan
    return df

def main(metadata_csv, features_csv, out_long_csv, out_wide_csv):
    # 1) Read files
    if not os.path.exists(metadata_csv):
        print(f"[ERROR] metadata_csv not found: {metadata_csv}")
        sys.exit(1)
    if not os.path.exists(features_csv):
        print(f"[ERROR] features_csv not found: {features_csv}")
        sys.exit(1)

    meta = pd.read_csv(metadata_csv)
    feats = pd.read_csv(features_csv)

    print(f"Loaded metadata: {meta.shape[0]} rows, features: {feats.shape[0]} rows")

    # 2) Identify patient id column in metadata and standardize
    meta_pid_col = find_patient_id_col(meta)
    print(f"Using metadata patient id column: '{meta_pid_col}'")

    # normalize patient id column in meta and features
    meta = meta.rename(columns={meta_pid_col: 'patient_id_meta'})
    meta['patient_id_meta'] = meta['patient_id_meta'].astype(str).str.strip()
    feats['patient_id'] = feats['patient_id'].astype(str).str.strip()
    feats['timepoint'] = feats['timepoint'].astype(str).str.strip()

    # 3) Create long merged table: features (patient_id,timepoint) + all metadata columns (patient-level)
    merged_long = feats.merge(meta, left_on='patient_id', right_on='patient_id_meta', how='left', suffixes=('','_meta'))
    print(f"Merged long shape (features + metadata): {merged_long.shape}")

    # 4) Add modality path columns for that specific timepoint (t1ce,t1,t2,flair,adc,segment) if present in metadata
    merged_long = add_timepoint_paths(merged_long, meta, 'patient_id_meta',
                                     modalities=['t1','t1ce','t2','flair','adc','segment'])
    # 5) Save long CSV
    merged_long.to_csv(out_long_csv, index=False)
    print(f"Saved merged long table to: {out_long_csv}  (rows: {len(merged_long)})")

    # 6) Create wide pivoted features (one row per patient)
    wide_feats = pivot_features_wide(feats)
    print(f"Pivoted wide features shape: {wide_feats.shape}")

    # 7) Merge wide features into metadata (left = metadata, right = wide features), reattach original metadata patient id name
    meta_for_merge = meta.rename(columns={'patient_id_meta': 'patient_id'}).copy()
    wide_merged = meta_for_merge.merge(wide_feats, on='patient_id', how='left')
    print(f"Wide merged shape: {wide_merged.shape}")

    # 8) Compute delta features (volume % change tp1/tp2 vs tp0)
    wide_merged = compute_delta_features(wide_merged)

    # 9) Save wide CSV
    wide_merged.to_csv(out_wide_csv, index=False)
    print(f"Saved merged wide table to: {out_wide_csv}  (rows: {len(wide_merged)})")

    # 10) Quick summaries
    print("\nQuick summaries:")
    print(" - patients with any features:", feats['patient_id'].nunique())
    print(" - total long rows (patient-timepoints):", len(merged_long))
    print(" - wide rows (patients):", len(wide_merged))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge features_basic.csv with metadata.csv into long & wide tables")
    parser.add_argument("--metadata_csv", required=True, help="Path to metadata.csv (clinical + filepaths)")
    parser.add_argument("--features_csv", required=True, help="Path to features_basic.csv (long format: patient_id, timepoint, features...)")
    parser.add_argument("--out_long_csv", default="./data/final_long.csv", help="Output merged long CSV (patient-timepoint rows)")
    parser.add_argument("--out_wide_csv", default="./data/final_wide.csv", help="Output merged wide CSV (one row per patient)")
    args = parser.parse_args()

    main(args.metadata_csv, args.features_csv, args.out_long_csv, args.out_wide_csv)
