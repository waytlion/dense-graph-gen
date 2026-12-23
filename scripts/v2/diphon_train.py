#!/usr/bin/env python3
"""v2 DiPhon training entry (no edits to external/diphon): config from configs/config_<model>.py,
run name <model>_s<seed> (ckpts in external/diphon/checkpoints/<name>/, auto-resume from last.ckpt),
optional OmegaConf dotlist overrides (e.g. train.num_epochs=3 general.check_val_every_n_epochs=1).
Usage (cwd = external/diphon): python ../../scripts/v2/diphon_train.py <model> <seed> [key=value ...]"""
import os, sys
sys.path.insert(0, os.getcwd())  # external/diphon (for `import main`)
from omegaconf import OmegaConf
import pytorch_lightning as pl
import main as m

model, seed, overrides = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
MC, Met, DS, _ = m.load_model_components(model)
cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(MC()), resolve=True))  # non-struct -> overridable
cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
cfg.general.device, cfg.general.use_wandb, cfg.general.seed, cfg.general.name = "cuda", False, seed, f"{model}_s{seed}"
print(OmegaConf.to_yaml(cfg))
pl.seed_everything(cfg.general.seed, workers=True)
m.run_train(None, cfg, cfg.general.name, Met, DS)
