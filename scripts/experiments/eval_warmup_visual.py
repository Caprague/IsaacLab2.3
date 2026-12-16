# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real-time visual evaluation of a stage-1 elevation warm-up checkpoint.

Loads a warm-up checkpoint (PoseEstimator / DisplacementEstimator /
NeuralElevationPredictor / RayProjection), drives one robot with the frozen GRU
locomotion policy, and visualises three point sets every few steps:

  * GT elevation points   (green)  -- privileged height-scanner hits (world)
  * LiDAR points          (red)    -- Mid360 raw hits (world, down-sampled)
  * predicted elevation   (blue)   -- U-Net completion grid mapped to world

Camera follows the robot. A rolling elevation-MAE curve is rendered with
matplotlib (Agg backend) to ``<out>/curve.png`` at each visualisation tick, and
the current/running error is printed to the console. Metrics are dumped to
``<out>/metrics.csv`` on exit.

Usage:
  bash scripts/train-cmd/... not required; run directly:
  ./isaaclab.sh -p scripts/experiments/eval_warmup_visual.py --steps 200
  ./isaaclab.sh -p scripts/experiments/eval_warmup_visual.py \
      --checkpoint logs/rsl_rl/Go2-ElevationWarmup/<run>/warmup_20000.pt
"""

import argparse
import glob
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

parser = argparse.ArgumentParser(description="Real-time visual eval of a warm-up elevation checkpoint.")
parser.add_argument("--task", type=str, default=DEFAULT_TASK)
parser.add_argument("--agent", type=str, default=DEFAULT_AGENT)
parser.add_argument("--num_envs", type=int, default=1, help="Keep 1 for a single followed robot.")
parser.add_argument("--steps", type=int, default=0, help="Number of control steps; 0 = run until window closes.")
parser.add_argument("--vis_interval", type=int, default=10, help="Refresh point clouds / curve every N steps.")
parser.add_argument("--print_interval", type=int, default=50, help="Print MAE every N steps.")
parser.add_argument("--lidar_stride", type=int, default=8, help="Down-sample LiDAR points (take every Nth).")
parser.add_argument("--warmup_checkpoint", type=str, default=None, help="Warm-up ckpt; defaults to latest warmup_*.pt.")
parser.add_argument("--freeze_checkpoint", type=str, default=None, help="Frozen GRU policy; defaults to latest.")
parser.add_argument("--out_dir", type=str, default=None, help="Output dir for curve.png / metrics.csv.")
parser.add_argument("--camera_offset", type=float, nargs=3, default=(-2.6, 0.0, 1.5), help="Third-person camera offset.")
cli_args.add_rsl_rl_args(parser)
parser.add_argument(
    "--gravity_slice", type=int, nargs=2, default=[8, 11], metavar=("START", "END"),
    help="Projected-gravity triple inside one proprio frame (GRU env: 8 11).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True  # needed for viewport camera state helpers
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, PROJECT_ROOT)
for _name in [name for name in list(sys.modules) if name == "rsl_rl" or name.startswith("rsl_rl.")]:
    sys.modules.pop(_name, None)

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rsl_rl.networks import (  # noqa: E402
    DisplacementEstimator,
    NeuralElevationPredictor,
    PersistentElevationGrid,
    PoseEstimator,
    RayProjection,
    build_elevation_input,
)
from rsl_rl.runners import DistillationRunner  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import isaaclab_tasks  # noqa: F401

def _depth_key(obs) -> str:
    """Prefer the metric (un-compressed) depth group produced by the warm-up env."""
    return "mid360_depth_raw" if "mid360_depth_raw" in obs else "mid360_depth"


WARMUP_ROOT = os.path.join(PROJECT_ROOT, "logs", "rsl_rl", "Go2-ElevationWarmup")
GRU_ROOT = os.path.join(PROJECT_ROOT, "logs", "rsl_rl", "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU")


def _latest_warmup() -> str | None:
    runs = sorted(glob.glob(os.path.join(WARMUP_ROOT, "*")))
    if not runs:
        return None
    cks = glob.glob(os.path.join(runs[-1], "warmup_*.pt"))
    cks.sort(key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
    return cks[-1] if cks else None


def _latest_freeze() -> str | None:
    runs = sorted(glob.glob(os.path.join(GRU_ROOT, "*")))
    if not runs:
        return None
    cks = glob.glob(os.path.join(runs[-1], "model_*.pt"))
    cks.sort(key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
    return cks[-1] if cks else None


def _quat_yaw(q: torch.Tensor) -> torch.Tensor:
    """Yaw from (w,x,y,z) quaternion(s)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _make_markers(prim: str, color, radius: float) -> VisualizationMarkers:
    cfg = VisualizationMarkersCfg(
        prim_path=prim,
        markers={
            "p": sim_utils.SphereCfg(
                radius=radius,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
        },
    )
    return VisualizationMarkers(cfg)


def _finite(pts: torch.Tensor) -> torch.Tensor:
    return pts[torch.isfinite(pts).all(dim=-1)]


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs

    # === 评估专用：关闭地形等级课程，随机地形排布（覆盖全部难度）===
    terrain_cfg = getattr(env_cfg.scene, "terrain", None)
    if terrain_cfg is not None:
        gen = getattr(terrain_cfg, "terrain_generator", None)
        if gen is not None:
            gen.curriculum = False
        if hasattr(terrain_cfg, "max_init_terrain_level"):
            terrain_cfg.max_init_terrain_level = None
        print("[INFO] terrain curriculum disabled; max_init_terrain_level=None (random terrains)", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device

    # --- frozen GRU locomotion policy ---
    freeze_ckpt = args_cli.freeze_checkpoint or _latest_freeze()
    if not freeze_ckpt or not os.path.isfile(freeze_ckpt):
        raise FileNotFoundError(f"frozen GRU checkpoint not found: {freeze_ckpt}")
    runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(freeze_ckpt, load_optimizer=False)
    frozen_module = runner.alg.policy
    frozen_policy = frozen_module.act_inference
    for p in frozen_module.parameters():
        p.requires_grad = False
    frozen_module.eval()

    # --- warm-up checkpoint ---
    warmup_ckpt = args_cli.warmup_checkpoint or _latest_warmup()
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
    elev_net = NeuralElevationPredictor(grid_size=30, in_channels=4).to(device)
    ray_proj = RayProjection(grid_size=30, resolution=0.1).to(device)
    grid_mem = PersistentElevationGrid(batch_size=args_cli.num_envs, grid_size=30, resolution=0.1, device=device)
    pose_est.load_state_dict(ck["pose_estimator"])
    disp_est.load_state_dict(ck["displacement_estimator"])
    elev_net.load_state_dict(ck["elevation_predictor"])
    ray_proj.load_state_dict(ck.get("ray_projection", {}), strict=False)
    pose_est.eval(); disp_est.eval(); elev_net.eval()

    print(f"[INFO] task={args_cli.task}  envs={args_cli.num_envs}")
    print(f"[INFO] frozen GRU : {freeze_ckpt}")
    print(f"[INFO] warm-up ck : {warmup_ckpt}")
    print(f"[INFO] proprio_dim={proprio_dim} history={hist_len}")

    # --- output dir ---
    out_dir = args_cli.out_dir or os.path.join(os.path.dirname(warmup_ckpt), "eval_vis")
    os.makedirs(out_dir, exist_ok=True)
    curve_path = os.path.join(out_dir, "curve.png")
    csv_path = os.path.join(out_dir, "metrics.csv")

    # --- 3D point-cloud markers ---
    viz_enabled = not args_cli.headless
    m_gt = m_lidar = m_pred = None
    viewport = camera_path = None
    if viz_enabled:
        m_gt = _make_markers("/Visuals/EvalGT", (0.0, 1.0, 0.0), 0.03)
        m_lidar = _make_markers("/Visuals/EvalLidar", (1.0, 0.0, 0.0), 0.015)
        m_pred = _make_markers("/Visuals/EvalPred", (0.0, 0.35, 1.0), 0.03)
        try:
            import omni  # noqa: F401
            from omni.kit.viewport.utility import get_viewport_from_window_name
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            from pxr import Gf, Sdf
            from isaaclab.sim.utils.stage import get_current_stage

            stage = get_current_stage()
            viewport = get_viewport_from_window_name("Viewport")
            camera_path = "/World/EvalCamera"
            cam_prim = stage.DefinePrim(camera_path, "Camera")
            cam_prim.GetAttribute("focalLength").Set(12.0)
            coi = cam_prim.GetProperty("omni:kit:centerOfInterest")
            if not coi or not coi.IsValid():
                cam_prim.CreateAttribute(
                    "omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d, True, Sdf.VariabilityUniform
                ).Set(Gf.Vec3d(0, 0, -10))
            if viewport is not None:
                viewport.set_active_camera(camera_path)
        except Exception as e:  # pragma: no cover - viewport optional
            print(f"[WARN] viewport camera unavailable, markers only: {e}")
            viewport = None

    cam_local = torch.tensor(args_cli.camera_offset, device=device)

    def follow_camera(base_pos: torch.Tensor, base_quat: torch.Tensor):
        if viewport is None or camera_path is None:
            return
        eye_w = quat_apply(base_quat.unsqueeze(0), cam_local.unsqueeze(0))[0] + base_pos
        tgt = base_pos + torch.tensor([0.0, 0.0, 0.2], device=device)
        st = ViewportCameraState(camera_path, viewport)
        st.set_position_world(Gf.Vec3d(*[float(v) for v in eye_w]), True)
        st.set_target_world(Gf.Vec3d(*[float(v) for v in tgt]), True)

    # grid cell geometry for mapping pred grid -> world
    gs, res, half = 30, 0.1, 1.5
    giy, gix = torch.meshgrid(
        torch.arange(gs, device=device), torch.arange(gs, device=device), indexing="ij"
    )
    g_lx = (-half + (gix + 0.5) * res).float()
    g_ly = (-half + (giy + 0.5) * res).float()

    # --- rolling plot ---
    fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=100)
    steps_hist: list[int] = []
    mae_hist: list[float] = []

    def redraw():
        ax.clear()
        ax.plot(steps_hist, mae_hist, color="#cc3333", lw=1.0, label="elev MAE")
        if len(mae_hist) >= 10:
            k = min(50, len(mae_hist))
            arr = np.convolve(np.asarray(mae_hist, dtype=np.float64), np.ones(k) / k, mode="valid")
            ax.plot(steps_hist[k - 1 :], arr, color="#3333cc", lw=1.6, label=f"MAE(ma{k})")
        ax.set_xlabel("step"); ax.set_ylabel("MAE [m]"); ax.grid(True, alpha=0.3)
        ax.set_title(f"elevation MAE  cur={mae_hist[-1]:.4f}  mean={np.mean(mae_hist):.4f}")
        if len(mae_hist) == 1:
            ax.legend(loc="upper right", fontsize=8)
        elif len(mae_hist) >= 1:
            ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(curve_path)

    step = 0
    running = True
    with torch.no_grad():
        while running:
            if args_cli.steps and step >= args_cli.steps:
                break
            if not simulation_app.is_running():
                break

            actions = frozen_policy(obs)
            obs, _, _, _ = env.step(actions)

            scene = env.unwrapped.scene
            robot = scene["robot"]
            base_pos = robot.data.root_pos_w[0]
            base_quat = robot.data.root_quat_w[0]

            proprio = obs["proprioception_noised"]
            depth = obs[_depth_key(obs)][:, : ray_proj.dir_base.shape[0]]

            angle, d_pred = pose_est(proprio)
            pitch_pred, roll_pred = angle[:, 0], angle[:, 1]
            # persistent grid: warp by the estimated world increment, expose prior
            disp = disp_est(proprio[:, -1], proprio[:, -2])
            grid_mem.accumulate_world(disp[:, 0], disp[:, 1], disp[:, 3], dz_w=disp[:, 2])
            prior_elev, prior_valid = grid_mem.prior_channels()

            local_elev = ray_proj(depth, pitch_pred, roll_pred, d_pred)  # [1,30,30]
            valid = (local_elev > ray_proj.hole_value + 1e-6).float()
            elev_in = build_elevation_input(local_elev, valid, prior_elev, prior_valid)
            pred, log_var = elev_net(elev_in)  # [1,30,30]
            # Fuse only on fresh depth frames (age is the last obs component, scaled x5).
            depth_age_eval = obs[_depth_key(obs)][:, ray_proj.dir_base.shape[0] :]
            if bool((depth_age_eval.reshape(-1) < 0.5).min()):
                grid_mem.fuse(pred.detach(), log_var.detach(), _quat_yaw(base_quat).reshape(-1), valid=valid)

            # elevation error over the FULL 30x30 grid vs wide-coverage height scan
            hs = scene.sensors["height_scanner_full"]
            # z relative to the base (negative below), matching RayProjection
            height_m = hs.data.ray_hits_w[..., 2] - hs.data.pos_w[:, 2:3]  # [1,900]
            gt30 = height_m.clamp(-3.0, 2.0).reshape(-1, 30, 30)
            mask = torch.isfinite(gt30)
            err = (pred - gt30).abs()
            mae = err[mask].mean().item() if mask.any() else float("nan")
            steps_hist.append(step)
            mae_hist.append(mae)

            if step % args_cli.vis_interval == 0:
                if viz_enabled:
                    # GT points: privileged height-scanner world hits (green)
                    gt_pts = _finite(hs.data.ray_hits_w[0])
                    if gt_pts.numel():
                        m_gt.visualize(translations=gt_pts)
                    # LiDAR points: raw Mid360 world hits, down-sampled (red)
                    lidar = scene.sensors["head_mid360_scanner"]
                    lidar_pts = _finite(lidar.data.ray_hits_w[0][:: args_cli.lidar_stride])
                    if lidar_pts.numel():
                        m_lidar.visualize(translations=lidar_pts)
                    # predicted elevation grid -> world (blue)
                    yaw = _quat_yaw(base_quat).item()
                    c, s = math.cos(yaw), math.sin(yaw)
                    bx, by, bz = (float(v) for v in base_pos)
                    lz = pred[0].clamp(-2.0, 0.0)
                    wx = bx + c * g_lx - s * g_ly
                    wy = by + s * g_lx + c * g_ly
                    wz = bz + lz
                    pred_pts = torch.stack([wx, wy, wz], dim=-1).reshape(-1, 3)
                    m_pred.visualize(translations=pred_pts)
                    follow_camera(base_pos, base_quat)
                redraw()

            if step % args_cli.print_interval == 0:
                cur = mae_hist[-1]
                mean = float(np.mean(mae_hist))
                print(f"[step {step:5d}] MAE={cur:.4f}  running_mean={mean:.4f}  n={len(mae_hist)}", flush=True)

            step += 1

        # final save
        redraw()
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("step,elev_mae\n")
            for st_, mv in zip(steps_hist, mae_hist):
                f.write(f"{st_},{mv:.6f}\n")
        print(f"[OK] curve={curve_path}")
        print(f"[OK] metrics={csv_path}")
        if mae_hist:
            print(f"[OK] final MAE={mae_hist[-1]:.4f}  mean={float(np.mean(mae_hist)):.4f}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
