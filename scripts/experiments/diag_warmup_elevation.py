# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Head-less quantitative diagnostics for a stage-1 elevation warm-up checkpoint.

The visual evaluation (``eval_warmup_visual.py``) is good for spotting gross
mistakes, but stair flattening and periphery drift are hard to quantify by eye.
This script runs the frozen GRU policy for a number of depth frames and reports
per-region error statistics:

  * elevation MAE / RMSE over the full 30x30 grid, on the central 17x11 window
    and on the periphery, and separately on *observed* vs *hole* cells,
  * horizontal gradient fidelity (``E|d pred| / E|d gt|`` and edge gain), which
    is the direct measure of "stairs turned into ramps",
  * gate statistics of the gated residual (``final = gate*raw + (1-gate)*input``)
    on observed vs hole cells; a gate close to 0 on observed cells means the
    geometric depth measurement is passed through and stays sharp,
  * pose / displacement estimator errors against simulator ground truth,
  * sanity checks on the ground-truth sensor (``pos_w`` offset, hit heights).

Usage::

    ./isaaclab.sh -p scripts/experiments/diag_warmup_elevation.py --frames 60
    ./isaaclab.sh -p scripts/experiments/diag_warmup_elevation.py \
        --warmup_checkpoint logs/rsl_rl/Go2-ElevationWarmup/<run>/warmup_20000.pt
"""

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
RSL_RL_SCRIPTS = os.path.join(PROJECT_ROOT, "scripts", "reinforcement_learning", "rsl_rl")
if RSL_RL_SCRIPTS not in sys.path:
    sys.path.insert(0, RSL_RL_SCRIPTS)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # isort: skip

DEFAULT_TASK = "Go2-Loco-Elevation-Warmup"
DEFAULT_AGENT = "rsl_rl_distillation_cfg_entry_point"

parser = argparse.ArgumentParser(description="Quantitative diagnostics for a warm-up elevation checkpoint.")
parser.add_argument("--task", type=str, default=DEFAULT_TASK)
parser.add_argument("--agent", type=str, default=DEFAULT_AGENT)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--frames", type=int, default=60, help="Number of depth frames (10Hz) to evaluate.")
parser.add_argument("--control_stride", type=int, default=5, help="Control steps per depth frame (50Hz/10Hz).")
parser.add_argument("--warmup_checkpoint", type=str, default=None)
parser.add_argument("--freeze_checkpoint", type=str, default=None)
parser.add_argument("--out_dir", type=str, default=None)
parser.add_argument(
    "--memory_oracle_disp",
    action="store_true",
    default=False,
    help="Diagnostic only: warp the persistent grid with simulator ground-truth increments "
    "instead of the displacement estimator, to separate fusion logic from estimator error.",
)
parser.add_argument("--seed", type=int, default=1234, help="Env seed (keeps terrain/init comparable across runs).")
parser.add_argument("--grid_size", type=int, default=30)
parser.add_argument("--resolution", type=float, default=0.1)
cli_args.add_rsl_rl_args(parser)
parser.add_argument(
    "--gravity_slice", type=int, nargs=2, default=[8, 11], metavar=("START", "END"),
    help="Projected-gravity triple inside one proprio frame (GRU env: 8 11).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, PROJECT_ROOT)
for _name in [name for name in list(sys.modules) if name == "rsl_rl" or name.startswith("rsl_rl.")]:
    sys.modules.pop(_name, None)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, euler_xyz_from_quat, quat_mul, quat_conjugate  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.networks import (  # noqa: E402
    DisplacementEstimator,
    NeuralElevationPredictor,
    PersistentElevationGrid,
    PoseEstimator,
    RayProjection,
    build_elevation_input,
)
from rsl_rl.runners import DistillationRunner  # noqa: E402

def _depth_key(obs) -> str:
    """Prefer the metric (un-compressed) depth group produced by the warm-up env."""
    return "mid360_depth_raw" if "mid360_depth_raw" in obs else "mid360_depth"


WARMUP_ROOT = os.path.join(PROJECT_ROOT, "logs", "rsl_rl", "Go2-ElevationWarmup")
GRU_ROOT = os.path.join(PROJECT_ROOT, "logs", "rsl_rl", "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU")


def _latest(pattern_dir: str, prefix: str) -> str | None:
    runs = sorted(glob.glob(os.path.join(pattern_dir, "*")))
    if not runs:
        return None
    cks = glob.glob(os.path.join(runs[-1], f"{prefix}_*.pt"))
    if not cks:
        return None
    cks.sort(key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))
    return cks[-1]


def _yaw_w(q: torch.Tensor) -> torch.Tensor:
    """World yaw from a (w, x, y, z) quaternion batch."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _grad_stats(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Horizontal gradient fidelity (cell-to-cell differences)."""
    mdx = mask[..., 1:] & mask[..., :-1]
    mdy = mask[:, 1:, :] & mask[:, :-1, :]
    gpx = pred[..., 1:] - pred[..., :-1]
    gtx = gt[..., 1:] - gt[..., :-1]
    gpy = pred[:, 1:, :] - pred[:, :-1, :]
    gty = gt[:, 1:, :] - gt[:, :-1, :]

    def _cat(a, b, ma, mb):
        vals = []
        if ma.any():
            vals.append(a[ma])
        if mb.any():
            vals.append(b[mb])
        return torch.cat(vals) if vals else None

    gp = _cat(gpx, gpy, mdx, mdy)
    gt_ = _cat(gtx, gty, mdx, mdy)
    if gp is None or gp.numel() == 0:
        return {}
    out = {
        "grad_pred_abs": float(gp.abs().mean()),
        "grad_gt_abs": float(gt_.abs().mean()),
        "grad_ratio": float(gp.abs().mean() / gt_.abs().mean().clamp_min(1e-6)),
        "grad_err": float((gp - gt_).abs().mean()),
    }
    # Edge cells only: where the ground truth has a pronounced step (>= 5cm per cell).
    edge = gt_.abs() >= 0.05
    if edge.any():
        out["edge_count_frac"] = float(edge.float().mean())
        out["edge_gain"] = float(gp[edge].abs().mean() / gt_[edge].abs().mean().clamp_min(1e-6))
        out["edge_abs_err"] = float((gp[edge] - gt_[edge]).abs().mean())
    # Flat cells: where GT is flat, prediction should stay flat.
    flat = gt_.abs() <= 0.01
    if flat.any():
        out["flat_pred_abs"] = float(gp[flat].abs().mean())
    return out


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    if getattr(env_cfg.scene, "terrain", None) is not None:
        gen = getattr(env_cfg.scene.terrain, "terrain_generator", None)
        if gen is not None:
            gen.curriculum = False
        if hasattr(env_cfg.scene.terrain, "max_init_terrain_level"):
            env_cfg.scene.terrain.max_init_terrain_level = None

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device
    scene = env.unwrapped.scene

    freeze_ckpt = args_cli.freeze_checkpoint or _latest(GRU_ROOT, "model")
    if not freeze_ckpt or not os.path.isfile(freeze_ckpt):
        raise FileNotFoundError(f"frozen GRU checkpoint not found: {freeze_ckpt}")
    runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(freeze_ckpt, load_optimizer=False)
    frozen_module = runner.alg.policy
    frozen_policy = frozen_module.act_inference
    for p in frozen_module.parameters():
        p.requires_grad = False
    frozen_module.eval()

    warmup_ckpt = args_cli.warmup_checkpoint or _latest(WARMUP_ROOT, "warmup")
    if not warmup_ckpt or not os.path.isfile(warmup_ckpt):
        raise FileNotFoundError(f"warm-up checkpoint not found: {warmup_ckpt}")
    ck = torch.load(warmup_ckpt, map_location="cpu", weights_only=False)

    obs = env.get_observations()
    proprio_dim = obs["proprioception_noised"].shape[-1]
    hist_len = obs["proprioception_noised"].shape[1]

    pose_est = PoseEstimator(
        history_length=hist_len, proprio_dim=proprio_dim, gravity_slice=tuple(args_cli.gravity_slice)
    ).to(device)
    disp_est = DisplacementEstimator(proprio_dim=proprio_dim).to(device)
    elev_net = NeuralElevationPredictor(grid_size=args_cli.grid_size, in_channels=4).to(device)
    ray_proj = RayProjection(grid_size=args_cli.grid_size, resolution=args_cli.resolution).to(device)
    grid_mem = PersistentElevationGrid(
        batch_size=args_cli.num_envs, grid_size=args_cli.grid_size, resolution=args_cli.resolution, device=device
    )
    pose_est.load_state_dict(ck["pose_estimator"])
    disp_est.load_state_dict(ck["displacement_estimator"])
    elev_net.load_state_dict(ck["elevation_predictor"])
    ray_proj.load_state_dict(ck.get("ray_projection", {}), strict=False)
    pose_est.eval(); disp_est.eval(); elev_net.eval()

    # Capture the gate of the gated residual for diagnostics.
    gate_store: dict[str, torch.Tensor] = {}

    def _gate_hook(_module, _inp, out):
        gate_store["gate"] = torch.sigmoid(out)

    gate_handle = elev_net.gate_head.register_forward_hook(_gate_hook)

    print(f"[INFO] frozen GRU : {freeze_ckpt}")
    print(f"[INFO] warm-up ck : {warmup_ckpt}")
    print(f"[INFO] proprio_dim={proprio_dim} history={hist_len} envs={args_cli.num_envs}")

    gs = args_cli.grid_size
    centre = (slice(None), slice(gs // 2 - 5, gs // 2 + 6), slice(gs // 2 - 8, gs // 2 + 9))

    # ---- sensor sanity check (one frame) ----
    hs = scene.sensors["height_scanner_full"]
    robot = scene["robot"]
    print(f"[SANITY] obs groups: { {k: tuple(v.shape[1:]) for k, v in obs.items()} }", flush=True)
    print(
        "[SANITY] base_z=%.3f  scanner_pos_w_z=%.3f  hit_z_mean=%.3f  gt30_mean=%.3f"
        % (
            float(robot.data.root_pos_w[:, 2].mean()),
            float(hs.data.pos_w[:, 2].mean()),
            float(hs.data.ray_hits_w[..., 2].mean()),
            float((hs.data.ray_hits_w[..., 2] - hs.data.pos_w[:, 2:3]).mean()),
        ),
        flush=True,
    )

    psi_est = torch.zeros(args_cli.num_envs, device=device)
    prev_base_pos = None
    prev_yaw = None
    prev_robot_pos = None
    records: list[dict[str, float]] = []
    gt_clean_all: list[torch.Tensor] = []

    with torch.no_grad():
        for frame in range(args_cli.frames):
            for _ in range(args_cli.control_stride):
                actions = frozen_policy(obs)
                obs, _, _, _ = env.step(actions)

            base_pos = robot.data.root_pos_w
            depth = obs[_depth_key(obs)][:, : ray_proj.dir_base.shape[0]]

            angle, d_pred = pose_est(obs["proprioception_noised"])
            disp = disp_est(obs["proprioception_noised"][:, -1], obs["proprioception_noised"][:, -2])
            yaw_now = _yaw_w(robot.data.root_quat_w)
            pos_now = robot.data.root_pos_w
            if args_cli.memory_oracle_disp:
                # ORACLE diagnostic: same fusion code path, but warped with ground truth.
                if prev_robot_pos is None:
                    warp_disp = torch.zeros(robot.data.root_pos_w.shape[0], 4, device=device)
                else:
                    dyaw_gt = yaw_now - prev_yaw
                    dyaw_gt = torch.atan2(torch.sin(dyaw_gt), torch.cos(dyaw_gt))
                    warp_disp = torch.cat([pos_now - prev_robot_pos, dyaw_gt.unsqueeze(-1)], dim=-1)
                psi_est = psi_est + warp_disp[:, 3]
            else:
                warp_disp = disp
                psi_est = psi_est + disp[:, 3]  # dead reckoning from the estimator only
            prev_robot_pos = pos_now.clone()
            prev_yaw = yaw_now.clone()
            grid_mem.accumulate_world(
                warp_disp[:, 0], warp_disp[:, 1], warp_disp[:, 3], dz_w=warp_disp[:, 2]
            )
            prior_elev, prior_valid = grid_mem.prior_channels()

            local_elev = ray_proj(depth, angle[:, 0], angle[:, 1], d_pred)
            valid = (local_elev > ray_proj.hole_value + 1e-6).float()
            elev_in = build_elevation_input(local_elev, valid, prior_elev, prior_valid)
            pred, log_var = elev_net(elev_in)
            gate = gate_store["gate"].squeeze(1)

            # z relative to the base (negative below), matching RayProjection
            gt30 = (hs.data.ray_hits_w[..., 2] - hs.data.pos_w[:, 2:3]).clamp(-3.0, 2.0).reshape(-1, gs, gs)
            mask = torch.isfinite(gt30)
            gt30 = torch.where(mask, gt30, torch.zeros_like(gt30))

            err = (pred - gt30).abs()
            rec: dict[str, float] = {}
            rec["mae_all"] = float(err[mask].mean())
            rec["rmse_all"] = float(((pred - gt30) ** 2)[mask].mean().sqrt())
            obs_m = mask & (valid > 0.5)
            hole_m = mask & (valid < 0.5)
            rec["coverage"] = float((valid > 0.5).float().mean())
            if obs_m.any():
                rec["mae_observed"] = float(err[obs_m].mean())
                # Error of the *raw* geometric projection (no network): isolates
                # pose/projection accuracy from network smoothing.
                rec["mae_measured_obs"] = float((local_elev - gt30).abs()[obs_m].mean())
            if hole_m.any():
                rec["mae_hole"] = float(err[hole_m].mean())
            rec["mae_centre"] = float(err[centre].mean())
            peri = mask.clone()
            peri[centre] = False
            if peri.any():
                rec["mae_periphery"] = float(err[peri].mean())

            # fused (memory) map readout for comparison with the single-frame output
            fused_readout = grid_mem.fuse(pred.detach(), log_var.detach(), psi_est, valid=valid)
            fused_s = fused_readout.squeeze(1)
            fused_valid = fused_s > (grid_mem.hole_value + 0.5)
            rec["prior_valid_frac"] = float((prior_valid > 0.5).float().mean())
            rec["fused_coverage"] = float(fused_valid.float().mean())
            # Fair A/B: compare on exactly the cells the fused map covers, so the
            # hole sentinel (-3) never enters the error average.
            both = mask & fused_valid
            if both.any():
                rec["mae_fused"] = float((fused_s - gt30)[both].abs().mean())
                rec["mae_single_same"] = float((pred - gt30)[both].abs().mean())
                rec["fused_gain"] = rec["mae_single_same"] - rec["mae_fused"]

            rec.update(_grad_stats(pred, gt30, mask))
            if obs_m.any():
                rec["gate_observed"] = float(gate[obs_m].mean())
            if hole_m.any():
                rec["gate_hole"] = float(gate[hole_m].mean())

            # pose / displacement estimator errors vs simulator truth
            roll_t, pitch_t, yaw_t = euler_xyz_from_quat(robot.data.root_quat_w)
            prior = pose_est._gravity_prior(obs["proprioception_noised"])
            if prior is not None:
                rec["pitch_prior_err"] = float((prior[0] - pitch_t).abs().mean())
                rec["roll_prior_err"] = float((prior[1] - roll_t).abs().mean())
            rec["pitch_err"] = float((angle[:, 0] - pitch_t).abs().mean())
            rec["roll_err"] = float((angle[:, 1] - roll_t).abs().mean())
            rec["pitch_bias"] = float((angle[:, 0] - pitch_t).mean())
            rec["roll_bias"] = float((angle[:, 1] - roll_t).mean())

            records.append(rec)
            if frame % 10 == 0:
                print(
                    "[frame %3d] mae=%.4f (obs=%.4f hole=%.4f) centre=%.4f peri=%.4f "
                    "grad_ratio=%.3f edge_gain=%.3f gate(obs/hole)=%.2f/%.2f cov=%.2f"
                    % (
                        frame,
                        rec["mae_all"],
                        rec.get("mae_observed", float("nan")),
                        rec.get("mae_hole", float("nan")),
                        rec["mae_centre"],
                        rec.get("mae_periphery", float("nan")),
                        rec.get("grad_ratio", float("nan")),
                        rec.get("edge_gain", float("nan")),
                        rec.get("gate_observed", float("nan")),
                        rec.get("gate_hole", float("nan")),
                        rec["coverage"],
                    ),
                    flush=True,
                )

    gate_handle.remove()

    summary = {}
    for key in records[0]:
        vals = [r[key] for r in records if key in r and np.isfinite(r[key])]
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    out_dir = args_cli.out_dir or os.path.join(os.path.dirname(warmup_ckpt), "diag")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": warmup_ckpt, "frames": args_cli.frames, "summary": summary}, f, indent=2)
    with open(os.path.join(out_dir, "per_frame.csv"), "w", encoding="utf-8") as f:
        keys = list(records[0].keys())
        f.write("frame," + ",".join(keys) + "\n")
        for i, r in enumerate(records):
            f.write(str(i) + "," + ",".join(f"{r.get(k, float('nan')):.6f}" for k in keys) + "\n")

    print("\n================ SUMMARY (mean +- std over frames) ================")
    for key, val in summary.items():
        print(f"{key:18s} {val['mean']: .4f} +- {val['std']:.4f}")
    print(f"[OK] wrote {out_dir}/summary.json and per_frame.csv")


if __name__ == "__main__":
    main()
    simulation_app.close()
