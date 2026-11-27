import pandas as pd
import wfdb

df = pd.read_csv("incart_symbol_counts_per_record.csv")

# Extract patient ID from header_comments (INCART records share patient numbers 1-32)
df["patient_id"] = df["header_comments"].str.extract(r"(patient\s*\d+)", expand=False).fillna(df["record"])
df["S_total"] = df.get("A", 0) + df.get("S", 0)
df["F_total"] = df.get("F", 0)

patient_summary = df.groupby("patient_id")[["N", "S_total", "V", "F_total"]].sum()

print("=== Per-Patient Summary (INCART) ===")
print(patient_summary.to_string())
print("\nPatients with nonzero S:", (patient_summary["S_total"] > 0).sum())
print("Patients with nonzero F:", (patient_summary["F_total"] > 0).sum())

# Check comments for symbol 'n' and 'B' records
print("\nRecords containing 'n':", df[df.get("n", 0) > 0]["record"].tolist())
print("Records containing 'B':", df[df.get("B", 0) > 0]["record"].tolist())

# Verify MIT-BIH subjects vs INCART
mit_records = wfdb.get_record_list("mitdb")
print("\nMIT-BIH total records:", len(mit_records))