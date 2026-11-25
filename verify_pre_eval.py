import glob
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

# 1. Check ambiguous detections across ALL records in DS1, DS2, INCART
for tag in ("ds1", "ds2", "incart"):
    df = pd.read_csv(f"data/validation/recall_by_record_{tag}.csv")
    amb_d = int(df["ambiguous_detections"].sum())
    amb_r = int(df["ambiguous_references"].sum())
    low = df[df["recall_mapped"] < 0.95]["record"].astype(str).tolist()
    print(f"{tag}: records={len(df)}, total_amb_det={amb_d}, total_amb_ref={amb_r}, recall<0.95={low}")

# 2. Append dated verification note to docs/amendments.md under Amendment 4
amd_path = Path("docs/amendments.md")
existing = amd_path.read_text(encoding="utf-8")
note = """
- **Pre-evaluation verification note (2026-11-26):**
  - Header and offset diagnostics completed for INCART records `I57` (12-lead including Lead `II` at `257 Hz`; `recall_mapped = 0.3360`, matched median offset `0.0 ms`; clinical notes: fusion beats, ventricular couplets on tachycardia) and `I05` (12-lead including Lead `II` at `257 Hz`; `recall_mapped = 0.6475`, matched median offset `4.0 ms`; clinical notes: paroxysmal VT). Matched beats show zero/near-zero alignment shift; unmatched beats are interpreted as detector misses, consistent with fusion and couplet morphology, not verified beat-by-beat.
  - Across all records in `recall_by_record_ds1.csv` (22), `recall_by_record_ds2.csv` (22), and `recall_by_record_incart.csv` (75), total `ambiguous_detections = 0` and `ambiguous_references = 0`.
  - **Locked analysis plan:** Primary INCART endpoint runs on all **75** pre-registered records. Exploratory exclusion list from `recall_by_record_incart.csv` (`recall_mapped < 0.95`) is fixed as `['I57', 'I05']` and will be reported separately as exploratory.
"""
if "Pre-evaluation verification note (2026-11-26):" not in existing:
    amd_path.write_text(existing.rstrip() + "\n" + note, encoding="utf-8")
    print("Appended pre-evaluation verification note to docs/amendments.md")

# 3. Check all 15 prediction files
files = sorted(glob.glob("preds/*_seed*.npz"))
print(f"Found {len(files)} prediction files:")
for f in files:
    print(" ", f, np.load(f)["logits"].shape)

# 4. Print git commit hash (if git repo exists)
try:
    h = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    print("git_commit:", h)
except Exception:
    print("git_commit: not a git repository yet")