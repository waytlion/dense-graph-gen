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

def load_reeval(run_dir):
    """Offline checkpoint re-eval (scripts/ablations/eval_ckpts_k256.sh) -> per-epoch MMD df.
    DiPhon: <run_dir>/epoch<N>.json; DeFoG: <run_dir>/epoch<N>/test_epoch0_res_0_general.txt."""
    import glob, json, os
    rows = []
    for p in glob.glob(f"{run_dir}/epoch*.json"):
        rows.append({"epoch": int(re.findall(r"epoch(\d+)", p)[-1]), **json.load(open(p))["entries"][0]["metrics"]})
    for p in glob.glob(f"{run_dir}/epoch*/test_epoch0_res_0_general.txt"):
        s = {k: float(v) for k, v in re.findall(r"^(\w+): \(([\d.e+-]+),", open(p).read(), re.M)}
        rows.append({"epoch": int(re.findall(r"epoch(\d+)", os.path.dirname(p))[-1]), **s})
    return pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True) if rows else pd.DataFrame(columns=["epoch"])
