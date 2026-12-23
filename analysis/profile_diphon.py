#!/usr/bin/env python3
"""Micro-benchmark DiPhon training & validation sub-phases with CUDA sync (zero edits to external/diphon).
Reports: per-phase ms (incl. dataloader wait, H2D copy), peak GPU mem, torch.profiler (GPU busy %, memcpy share,
kernels & host syncs per step, top ops), val sampler/metrics split, sampling batch-size sweep (s/graph, peak mem).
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
from src.dataset.utils import DistributionNodes, compute_reference_metrics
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
    p.add_argument("--trace-steps", type=int, default=3, help="torch.profiler train steps (0 = skip)")
    p.add_argument("--sweep", type=str, default="1,2,4,8,16", help="Sampling batch sizes as multiples of train bs ('' = skip)")
    p.add_argument("--sweep-scales", type=int, default=50, help="Reverse-SDE steps per sweep point (also timed at half -> fixed vs per-step cost)")
    p.add_argument("--no-plot", action="store_true", help="Sweep only: no-op the snapshot plotting inside PCSolver.solve (pure sampling cost)")
    p.add_argument("--train-bs-mult", type=int, default=1, help="Multiply cfg.data.batch_size (train bs lever)")
    p.add_argument("--no-active-check", action="store_true", help="Profile-only patch: drop redundant `if not active.any(): break` sync in _perturb_data")
    args = p.parse_args()
    torch.manual_seed(0)

    if args.tf32:
        torch.set_float32_matmul_precision("high")

    MC, MetricsClass, DatasetClass, _ = m.load_model_components(args.model)
    cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(MC()), resolve=True))
    cfg.general.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.general.use_wandb = False
    if args.val_samples is not None:
        cfg.sampler.test_graphs = args.val_samples
    cfg.data.batch_size *= args.train_bs_mult

    dm = DatasetClass(cfg); dm.setup()
    node_dist = DistributionNodes(prob=dm.node_counts())
    metrics = MetricsClass(dm)
    ref = compute_reference_metrics(dm, metrics)  # untimed; run with SKIP_REF=1 to skip (not needed with --skip-val)
    mod = DiffusionGraphModule(cfg, metrics, ref_metrics=ref, node_dist=node_dist).to(cfg.general.device)
    if args.no_active_check:  # identical math: for i < max_full at least one graph is active
        import inspect, re, textwrap, types, src.train.trainer_graph as tg
        code, n = re.subn(r"\n\s*if not active\.any\(\):\s*\n\s*break", "",
                          textwrap.dedent(inspect.getsource(tg.DiffusionGraphModule._perturb_data)))
        assert n == 1, "active.any() check not found"
        ns = {}; exec(code, tg.__dict__, ns)
        mod._perturb_data = types.MethodType(ns["_perturb_data"], mod)
    if args.compile_perturb:
        mod._perturb_data = torch.compile(mod._perturb_data)
    opt = mod.configure_optimizers()
    mod.train()

    loader = dm.train_dataloader()
    it = iter(loader)
    keys = ["dataloader_wait", "h2d_copy", "perturb_data", "feature_extractor", "model_fwd", "backward_opt"]
    acc = {k: [] for k in keys}

    def next_batch():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader); return next(it)

    def to_dev(batch):
        _, adj, obs, _ = mod._extract_batch_tensors(batch)
        return adj.to(cfg.general.device), (obs.to(cfg.general.device) if obs is not None else None)

    def plain_step(batch):  # same work as a training step, no extra syncs (for torch.profiler)
        adj, obs = to_dev(batch)
        flags = node_flags(adj, obs); t = mod._sample_time(adj.size(0))
        adj_t, adj_ts = mod._perturb_data(adj, flags, t)
        extra = mod.feature_extractor(mod._edge_channels(adj_ts if mod.use_sampled_features else adj_t), flags)
        pred = mod._run_model(extra, torch.cat((extra.y.float(), t.unsqueeze(1)), dim=1).float(), flags)
        opt.zero_grad(set_to_none=True)
        mod.train_loss(masked_pred_E=pred.E, true_E=mod._edge_channels(adj)).backward(); opt.step(); mod._update_ema()

    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps + 2):  # 2 warmup steps
        t0 = time.perf_counter(); batch = next_batch(); t_load = (time.perf_counter() - t0) * 1000.0
        (adj, obs), t_h2d = timed(lambda: to_dev(batch))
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
            for k, v in zip(keys, (t_load, t_h2d, t_pert, t_feat, t_fwd, t_bwd)):
                acc[k].append(v)

    means = {k: sum(v) / len(v) for k, v in acc.items()}
    tot = sum(means.values())
    gb = lambda b: b / 1024**3
    gpu_tot = gb(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else 0
    print(f"\n=== DiPhon Train Profile: {args.model} (bs={cfg.data.batch_size}, N={cfg.data.max_node_num}, "
          f"tf32={args.tf32}, compile={args.compile_perturb}, no_active_check={args.no_active_check}) ===")
    for k in keys:
        print(f"  {k:<20} {means[k]:8.1f} ms  ({100 * means[k] / tot:5.1f}%)")
    print(f"  {'TOTAL / batch':<20} {tot:8.1f} ms  -> ~{tot * len(loader) / 1000:.2f} s/epoch ({len(loader)} batches)")
    if torch.cuda.is_available():
        print(f"  peak GPU mem (train) {gb(torch.cuda.max_memory_allocated()):6.1f} / {gpu_tot:.0f} GB")

    if args.trace_steps > 0 and torch.cuda.is_available():  # where does GPU time go? idle, memcpy, syncs, #kernels
        from torch.profiler import profile, ProfilerActivity
        batches = [next_batch() for _ in range(args.trace_steps)]
        sync(); t0 = time.perf_counter()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for b in batches: plain_step(b)
            sync()
        wall_us = (time.perf_counter() - t0) * 1e6
        ka = prof.key_averages()
        dev = lambda e: getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
        gpu_rows = [e for e in ka if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA]  # kernels/memcpy only
        busy = sum(dev(e) for e in gpu_rows)
        memcpy = sum(dev(e) for e in gpu_rows if "memcpy" in e.key.lower())
        n_kern = sum(e.count for e in gpu_rows)
        n_sync = sum(e.count for e in ka if e.key == "cudaStreamSynchronize")
        step_us = (tot - means["dataloader_wait"]) * 1000.0  # unprofiled step time (profiler inflates wall)
        print(f"\n=== torch.profiler ({args.trace_steps} train steps) ===")
        print(f"  GPU busy             {100 * busy / args.trace_steps / step_us:5.1f}% of unprofiled step "
              f"({100 * busy / wall_us:.1f}% of profiled wall; rest = GPU idle: launch overhead / CPU / syncs)")
        print(f"  memcpy (H2D/D2H/D2D) {100 * memcpy / max(busy, 1):5.1f}% of GPU time")
        print(f"  kernels / step       {n_kern / args.trace_steps:8.0f}   (avg {busy / max(n_kern, 1):.1f} us each)")
        print(f"  host syncs / step    {n_sync / args.trace_steps:8.0f}")
        try: print(ka.table(sort_by="self_cuda_time_total", row_limit=12))
        except Exception: print(ka.table(sort_by="self_device_time_total", row_limit=12))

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
        _, t_plot = timed(lambda: close_figure(plot_graph_comparison(adj[0], adj_pred[0], adj_t[0], t_val=t[0].item())))
        with mod._using_sampler_model(mod._get_eval_model()):
            (samples, fig, _), t_samp = timed(lambda: mod.sampler.sample(return_adjs=True))
            close_figure(fig)
        _, t_met = timed(lambda: (metrics.reset(), metrics.forward(samples, ref_metrics=ref, local_rank=0, test=False)))
        v_tot = t_plot * len(dm.val_dataloader()) + t_samp + t_met
        print(f"\n=== DiPhon Val Profile (k={cfg.sampler.test_graphs}, {len(dm.val_dataloader())} val batches) ===")
        print(f"  {'val_plot (all b)':<20} {t_plot * len(dm.val_dataloader()) / 1000:8.2f} s   ({100 * t_plot * len(dm.val_dataloader()) / v_tot:5.1f}%)")
        print(f"  {'val_sampler':<20} {t_samp / 1000:8.2f} s   ({100 * t_samp / v_tot:5.1f}%)")
        print(f"  {'val_metrics':<20} {t_met / 1000:8.2f} s   ({100 * t_met / v_tot:5.1f}%)")
        print(f"  {'TOTAL / val':<20} {v_tot / 1000:8.2f} s")

    if args.sweep and torch.cuda.is_available():  # sampling batch size sweep: s/graph (1000-step equiv) + peak mem
        from src.sample.sampler import Sampler
        if args.no_plot:
            import src.sample.solver as sol
            sol.plot_graph_snapshots = sol.plot_heatmap_snapshots = lambda *a, **k: None
            sol.save_figure = lambda *a, **k: None
        model = mod._get_eval_model().eval()
        S2, S1 = args.sweep_scales, args.sweep_scales // 2
        print(f"\n=== Sampling batch sweep (timed at {S1} & {S2} reverse steps -> per-step + fixed cost; "
              f"s/graph = (fixed + 1000*step)/bs; train bs={cfg.data.batch_size}) ===")
        print("  fixed = per-call cost independent of #steps (solve() plots 100 snapshots + heatmap)")

        def solve_ms(b, scales, flags=None):
            c = OmegaConf.create(OmegaConf.to_container(cfg))
            c.sampler.batch_size = b; c.sde.num_scales = scales
            s = Sampler(c, model, node_dist=node_dist)
            with torch.no_grad():
                flags = s._make_flags() if flags is None else flags
                return flags, timed(lambda: s.solver.solve(flags))[1]

        base = None
        for f in [int(x) for x in args.sweep.split(",")]:
            b = cfg.data.batch_size * f
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                flags, _ = solve_ms(b, 2)  # warmup
                _, t1 = solve_ms(b, S1, flags); _, t2 = solve_ms(b, S2, flags)
                step = max(t2 - t1, 0) / (S2 - S1); fixed = max(t2 - S2 * step, 0)
                per_graph = (fixed + 1000 * step) / 1000 / b
                base = base or per_graph
                print(f"  bs={b:<5} {per_graph:8.3f} s/graph  speedup x{base / per_graph:4.1f}  step {step:7.1f} ms  "
                      f"fixed {fixed / 1000:6.1f} s  peak {gb(torch.cuda.max_memory_allocated()):5.1f}/{gpu_tot:.0f} GB")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e): raise
                print(f"  bs={b:<5} OOM"); break


if __name__ == "__main__":
    main()
