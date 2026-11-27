import collections
import wfdb
import pandas as pd

DB = "incartdb"
records = wfdb.get_record_list(DB)
rows, total = [], collections.Counter()

for rec in records:
    hdr = wfdb.rdheader(rec, pn_dir=DB)
    ann = wfdb.rdann(rec, "atr", pn_dir=DB)
    syms = collections.Counter(ann.symbol)
    total.update(syms)
    rows.append({
        "record": rec,
        "header_comments": " | ".join(hdr.comments),
        **syms
    })

df = pd.DataFrame(rows).fillna(0)
print("Total Records:", len(records))
print("Symbol Histogram:", dict(total))
df.to_csv("incart_symbol_counts_per_record.csv", index=False)
print("Saved CSV successfully!")