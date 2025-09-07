# src/features.py
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
import argparse
import os

def voxel_volume_cc(img):
    """Compute voxel volume in cubic centimeters."""
    zooms = img.header.get_zooms()[:3]
    return np.prod(zooms) / 1000.0  # mm³ → cm³

def extract_features(image_path, mask_path):
    """Extract basic tumor features from image + mask."""
    if not image_path or not mask_path:
        return None

    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print(f"⚠️ Missing file: {image_path} or {mask_path}")
        return None

    try:
        # Load image and mask
        img = nib.load(image_path)
        img_data = np.squeeze(img.get_fdata(dtype=np.float32))
        mask = np.squeeze(nib.load(mask_path).get_fdata())

        # Force integer mask
        mask = mask.astype(np.int32)

        # Binary mask (all tumor > 0)
        mask_bin = (mask > 0).astype(np.uint8)

        if mask_bin.sum() == 0:
            return None

        # Sanity check shapes
        if img_data.shape != mask_bin.shape:
            print(f"⚠️ Shape mismatch: {img_data.shape} vs {mask_bin.shape}")
            return None

        # Features
        vv = voxel_volume_cc(img)
        volume = mask_bin.sum() * vv

        tumor_pixels = img_data[mask_bin == 1]
        mean_int = float(np.mean(tumor_pixels))
        std_int = float(np.std(tumor_pixels))
        max_int = float(np.max(tumor_pixels))

        # Connected components
        labeled, num_comp = ndimage.label(mask_bin)

        return {
            "volume_cc": volume,
            "mean_intensity": mean_int,
            "std_intensity": std_int,
            "max_intensity": max_int,
            "num_components": int(num_comp),
        }

    except Exception as e:
        print(f"❌ Error processing {image_path} / {mask_path}: {e}")
        return None

def main(metadata_csv, out_csv):
    df_meta = pd.read_csv(metadata_csv)
    results = []

    # detect timepoints (tp0, tp1, tp2…)
    timepoints = sorted({c.split("_tp")[-1] for c in df_meta.columns if "_tp" in c})

    for _, row in df_meta.iterrows():
        patient_id = row["Patient ID"]

        for tp in timepoints:
            img_col = f"t1ce_tp{tp}"
            mask_col = f"segment_tp{tp}"

            if img_col in row and mask_col in row:
                img_path = row[img_col]
                mask_path = row[mask_col]

                feats = extract_features(img_path, mask_path)
                if feats:
                    feats["patient_id"] = patient_id
                    feats["timepoint"] = tp
                    results.append(feats)

    if results:
        df_out = pd.DataFrame(results)
        df_out.to_csv(out_csv, index=False)
        print(f"✅ Features saved to {out_csv}")
        print(df_out.head())
    else:
        print("⚠️ No features extracted")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", required=True, help="Path to metadata.csv")
    parser.add_argument("--out_csv", required=True, help="Path to save extracted features")
    args = parser.parse_args()

    main(args.metadata_csv, args.out_csv)
