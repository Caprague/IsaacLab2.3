#!/usr/bin/env python3
"""Load the rebuilt asset in Isaac Sim/PhysX and report its effective physics state."""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parent
DEFAULT_ASSET = ROOT / "rebuilt/go2_mid360_rebuilt.usd"

parser = argparse.ArgumentParser()
parser.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
parser.add_argument("--steps", type=int, default=0)
args = parser.parse_args()
REBUILT_ASSET = args.asset.resolve()

app_launcher = AppLauncher(headless=True)

import torch

from isaaclab.assets import Articulation
from isaaclab.sim import build_simulation_context
from isaaclab_assets.robots.unitree import UNITREE_GO2_SELF_COLIISIONS_CFG


def main() -> None:
    cfg = UNITREE_GO2_SELF_COLIISIONS_CFG.replace(prim_path="/World/Rebuilt/Robot")
    cfg.spawn = cfg.spawn.replace(usd_path=str(REBUILT_ASSET))

    with build_simulation_context(
        device="cuda:0",
        gravity_enabled=False,
        add_ground_plane=False,
    ) as sim:
        robot = Articulation(cfg)
        print("[PROBE] Articulation object created", flush=True)
        sim.reset()
        print("[PROBE] Simulation reset complete", flush=True)

        masses = robot.root_physx_view.get_masses()[0].detach().cpu()
        print("[PROBE] Mass query complete", flush=True)
        inertias = robot.root_physx_view.get_inertias()[0].detach().cpu()
        print("[PROBE] Inertia query complete", flush=True)
        coms = robot.root_physx_view.get_coms()[0].detach().cpu()
        print("[PROBE] COM query complete", flush=True)
        print(f"asset={REBUILT_ASSET}", flush=True)
        print(
            f"bodies={robot.num_bodies} joints={robot.num_joints} fixed_base={robot.is_fixed_base}",
            flush=True,
        )
        print(f"total_mass_kg={masses.sum().item():.9f}", flush=True)
        print(f"base_mass_kg={masses[0].item():.9f}", flush=True)
        print(f"base_com_m={coms[0, :3].tolist()}", flush=True)
        print(f"base_inertia={inertias[0].tolist()}", flush=True)

        for _ in range(args.steps):
            sim.step(render=False)
        if args.steps:
            linear_velocity = robot.data.root_lin_vel_w[0].detach().cpu()
            angular_velocity = robot.data.root_ang_vel_w[0].detach().cpu()
            print(f"after_{args.steps}_steps_linear_velocity={linear_velocity.tolist()}")
            print(f"after_{args.steps}_steps_angular_velocity={angular_velocity.tolist()}")
            finite = torch.isfinite(linear_velocity).all().item() and torch.isfinite(angular_velocity).all().item()
            print(f"finite={finite}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
