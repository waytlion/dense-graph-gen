#!/usr/bin/env python3
"""Micro-benchmark DiPhon training & validation sub-phases with CUDA sync (zero edits to external/diphon).
Usage (from repo root, on a GPU node in defog env):
  python analysis/profile_diphon.py --model qm9_pure --steps 10
  python analysis/profile_diphon.py --model collab_n58_82_pure --steps 5 --tf32 --val-samples 64
"""
import argparse, os, sys, time
import torch, torch.nn.functional as F
from omegaconf import OmegaConf

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIPHON = os.path.join(REPO, "external", "diphon")
sys.path.insert(0, DIPHON)
os.chdir(DIPHON)

import main as m
from src.dataset.utils import DistributionNodes
from src.train.trainer_graph import DiffusionGraphModule
from src.utils import node_flags
from src.visualization.plots import close_figure, plot_graph_comparison


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn):
    sync(); t0 = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t0) * 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qm9_pure")
    p.add_argument("--steps", type=int, default=10, help="Timed train batches (after 2 warmup)")
    p.add_argument("--val-samples", type=int, default=None, help="Override cfg.sampler.test_graphs")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--tf32", action="store_true", help="Enable torch.set_float32_matmul_precision('high')")
    p.add_argument("--compile-perturb", action="store_true", help="Wrap _perturb_data with torch.compile")
    args = p.parse_args()

    if args.tf32:
        torch.set_float32_matmul_precision("high")

    MC, MetricsClass, DatasetClass, _ = m.load_model_components(args.model)
    cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(MC()), resolve=True))
    cfg.general.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.general.use_wandb = False
    if args.val_samples is not None:
        cfg.sampler.test_graphs = args.val_samples

    dm = DatasetClass(cfg); dm.setup()
    node_dist = DistributionNodes(prob=dm.node_counts())
    metrics = MetricsClass(dm)
    mod = DiffusionGraphModule(cfg, metrics, ref_metrics=None, node_dist=node_dist).to(cfg.general.device)
    if args.compile_perturb:
        mod._perturb_data = torch.compile(mod._perturb_data)
    opt = mod.configure_optimizers()
    mod.train()

    loader = dm.train_dataloader()
    it = iter(loader)
    keys = ["perturb_data", "feature_extractor", "model_fwd", "backward_opt"]
    acc = {k: [] for k in keys}

    for step in range(args.steps + 2):  # 2 warmup steps
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        _, adj, obs, _ = mod._extract_batch_tensors(batch)
        adj = adj.to(cfg.general.device)
        obs = obs.to(cfg.general.device) if obs is not None else None
        flags = node_flags(adj, obs)
        t = mod._sample_time(adj.size(0))

        (adj_t, adj_ts), t_pert = timed(lambda: mod._perturb_data(adj, flags, t))
        edge_true = mod._edge_channels(adj)
        feat_in = mod._edge_channels(adj_ts if mod.use_sampled_features else adj_t)
        extra, t_feat = timed(lambda: mod.feature_extractor(feat_in, flags))
        y = torch.cat((extra.y.float(), t.unsqueeze(1)), dim=1).float()
        pred, t_fwd = timed(lambda: mod._run_model(extra, y, flags))

        def bwd():
            opt.zero_grad(set_to_none=True)
            loss = mod.train_loss(masked_pred_E=pred.E, true_E=edge_true)
            loss.backward(); opt.step(); mod._update_ema()
            return loss.item()
        _, t_bwd = timed(bwd)

        if step >= 2:
            for k, v in zip(keys, (t_pert, t_feat, t_fwd, t_bwd)):
                acc[k].append(v)

    means = {k: sum(v) / len(v) for k, v in acc.items()}
    tot = sum(means.values())
    print(f"\n=== DiPhon Train Profile: {args.model} (bs={cfg.data.batch_size}, N={cfg.data.max_node_num}, "
          f"tf32={args.tf32}, compile={args.compile_perturb}) ===")
    for k in keys:
        print(f"  {k:<20} {means[k]:8.1f} ms  ({100 * means[k] / tot:5.1f}%)")
    print(f"  {'TOTAL / batch':<20} {tot:8.1f} ms  -> ~{tot * len(loader) / 1000:.2f} s/epoch ({len(loader)} batches)")

    if not args.skip_val:
        mod.eval()
        val_batch = next(iter(dm.val_dataloader()))
        _, adj, obs, _ = mod._extract_batch_tensors(val_batch)
        adj = adj.to(cfg.general.device)
        obs = obs.to(cfg.general.device) if obs is not None else None
        flags = node_flags(adj, obs); t = mod._sample_time(adj.size(0))
        adj_t, adj_ts = mod._perturb_data(adj, flags, t)
        feat_in = mod._edge_channels(adj_ts if mod.use_sampled_features else adj_t)
        with torch.no_grad():
            extra = mod.feature_extractor(feat_in, flags)
            y = torch.cat((extra.y.float(), t.unsqueeze(1)), dim=1).float()
            pred = mod._get_eval_model()(extra.X.float(), extra.E.float(), y, flags)
            adj_pred = F.softmax(pred.E, dim=-1)[..., 1:].sum(dim=-1).float()
        _, t_plot = timed(lambda: close_figure(plot_graph_comparison(adj[0], adj_pred[0], adj_t[0], t[0].item())))
        with mod._using_sampler_model(mod._get_eval_model()):
            (samples, fig, _), t_samp = timed(lambda: mod.sampler.sample(return_adjs=True))
            close_figure(fig)
        _, t_met = timed(lambda: (metrics.reset(), metrics.forward(samples, ref_metrics=None, local_rank=0, test=False)))
        v_tot = t_plot * len(dm.val_dataloader()) + t_samp + t_met
        print(f"\n=== DiPhon Val Profile (k={cfg.sampler.test_graphs}, {len(dm.val_dataloader())} val batches) ===")
        print(f"  {'val_plot (all b)':<20} {t_plot * len(dm.val_dataloader()) / 1000:8.2f} s   ({100 * t_plot * len(dm.val_dataloader()) / v_tot:5.1f}%)")
        print(f"  {'val_sampler':<20} {t_samp / 1000:8.2f} s   ({100 * t_samp / v_tot:5.1f}%)")
        print(f"  {'val_metrics':<20} {t_met / 1000:8.2f} s   ({100 * t_met / v_tot:5.1f}%)")
        print(f"  {'TOTAL / val':<20} {v_tot / 1000:8.2f} s")


if __name__ == "__main__":
    main()
