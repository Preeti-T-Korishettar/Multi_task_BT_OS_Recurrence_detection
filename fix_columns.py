import pandas as pd
import os

# ✅ Full absolute paths
input_path = r"D:\downloads\MajorProject\data\final_wide.csv"
output_path = r"D:\downloads\MajorProject\data\final_wide_fixed.csv"

# Check file exists
if not os.path.exists(input_path):
    raise FileNotFoundError(f"❌ File not found: {input_path}")

# Read the file
df = pd.read_csv(input_path)

# ✅ Rename columns to match what multitask_survival.py expects
df.rename(columns={
    "patient_id": "PatientID",
    "Progression free survival [PFS] (days)": "PFS",
    "Overall survival [OS] (days)": "OS",
    "Right Censored": "OS_event"
}, inplace=True)

# Save the corrected file
df.to_csv(output_path, index=False)
print(f"✅ Columns renamed and saved to: {output_path}")
