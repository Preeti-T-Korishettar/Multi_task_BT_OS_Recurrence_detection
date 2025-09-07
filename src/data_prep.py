# src/data_prep.py
import os
import glob
import pandas as pd
import argparse

def find_scan(patient_dir, timepoint, modalities=['t1','t1ce','t2','flair','adc','segment']):
    """
    Find MRI files for a given patient at a given timepoint.
    Supports both .nii and .nii.gz files.
    Returns a dictionary: modality -> file path (or None if missing)
    """
    files = {}
    tp_folder = os.path.join(patient_dir, str(timepoint))
    if not os.path.exists(tp_folder):
        return None
    for mod in modalities:
        # match both .nii and .nii.gz
        pattern = os.path.join(tp_folder, f'*{mod}*.nii*')
        fls = glob.glob(pattern)
        files[mod] = fls[0] if fls else None
    return files

def main(data_root, clinical_csv, out_csv='data/metadata.csv'):
    # Convert to absolute path for safety
    data_root = os.path.abspath(data_root)
    clinical_csv = os.path.abspath(clinical_csv)
    out_csv = os.path.abspath(out_csv)

    # Read clinical CSV
    clinical = pd.read_csv(clinical_csv)
    rows = []

    # Iterate through each patient in clinical data
    for idx, row in clinical.iterrows():
        pid = str(row['Patient ID']).strip()
        patient_dir = os.path.join(data_root, pid)

        if not os.path.exists(patient_dir):
            print(f"Patient folder missing: {pid} (skipping)")
            continue

        entry = {'Patient ID': pid}

        # Map scans at timepoints 0,1,2
        for tp in [0,1,2]:
            scans = find_scan(patient_dir, tp)
            if scans:
                for k, v in scans.items():
                    entry[f"{k}_tp{tp}"] = v
            else:
                # If timepoint folder missing, set all modalities to None
                for mod in ['t1','t1ce','t2','flair','adc','segment']:
                    entry[f"{mod}_tp{tp}"] = None

        rows.append({**row, **entry})

    # Save metadata CSV
    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(out_csv, index=False)
    print(f"Metadata saved to: {out_csv}")
    print(f"Total patients processed: {len(rows)}")

if __name__=='__main__':
    parser = argparse.ArgumentParser(description="Map RHUH-GBM MRI scans to clinical data")
    parser.add_argument('--data_root', required=True, help='Path to RHUH-GBM_nii_v1 folder')
    parser.add_argument('--clinical_csv', required=True, help='Path to clinical CSV')
    parser.add_argument('--out_csv', default='data/metadata.csv', help='Output metadata CSV')
    args = parser.parse_args()
    main(args.data_root, args.clinical_csv, args.out_csv)
