#!/usr/bin/env python3
"""Render a fixed camera view of the rebuilt Go2 Mid360 asset."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--asset", type=Path, default=ROOT / "rebuilt/go2_mid360_rebuilt.usd")
parser.add_argument("--output", type=Path, default=ROOT / "rebuilt/go2_mid360_preview.png")
args = parser.parse_args()
REBUILT_ASSET = args.asset.resolve()
OUTPUT_IMAGE = args.output.resolve()

app_launcher = AppLauncher(headless=True, enable_cameras=True)

import matplotlib.image as mpimg
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import build_simulation_context
from isaaclab_assets.robots.unitree import UNITREE_GO2_SELF_COLIISIONS_CFG


def main() -> None:
    cfg = UNITREE_GO2_SELF_COLIISIONS_CFG.replace(prim_path="/World/Robot")
    cfg.spawn = cfg.spawn.replace(usd_path=str(REBUILT_ASSET))
    camera_cfg = CameraCfg(
        prim_path="/World/Camera",
        update_period=0,
        height=720,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 100.0),
        ),
    )

    with build_simulation_context(
        device="cuda:0",
        gravity_enabled=False,
        add_ground_plane=True,
        auto_add_lighting=True,
    ) as sim:
        Articulation(cfg)
        camera = Camera(camera_cfg)
        sim.reset()
        eyes = torch.tensor([[1.05, -1.15, 0.95]], device="cuda:0")
        targets = torch.tensor([[0.15, 0.0, 0.32]], device="cuda:0")
        camera.set_world_poses_from_view(eyes, targets)
        for _ in range(12):
            sim.step(render=True)
        rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
        OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)
        mpimg.imsave(OUTPUT_IMAGE, rgb)
        print(f"saved={OUTPUT_IMAGE}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
