"""Shared helpers for analysis scripts."""
import ast, re
import pandas as pd

def load_diphon(paths):
    rows, ref = [], None
    for i, p in enumerate(paths):
        epoch = 0
        for line in open(p, errors="replace"):
            if m := re.findall(r"Epoch (\d+)", line): epoch = int(m[-1])
            if not line.startswith("Sampling statistics"): continue
            s = ast.literal_eval(line[len("Sampling statistics"):].strip())
            if "average_ratio" not in s: ref = s  # ref lines: val, then test -> keep last
            elif i == 0 or epoch > 0: rows.append({"epoch": epoch, **s})
    return pd.DataFrame(rows).drop_duplicates("epoch", keep="last"), ref
