#!/usr/bin/env python3
"""Inspect a rebuilt asset's hierarchy, physics APIs, bounds, and collision policy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent
REMOVED_PATHS = (
    "/go2_description/Head_upper",
    "/go2_description/Head_lower",
    "/go2_description/base/radar",
    "/go2_description/base/Head_upper_joint",
)
PURPOSES = [
    UsdGeom.Tokens.default_,
    UsdGeom.Tokens.render,
    UsdGeom.Tokens.proxy,
    UsdGeom.Tokens.guide,
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, default=ROOT / "rebuilt/go2_mid360_rebuilt.usd")
    args = parser.parse_args()
    asset = args.asset.resolve()

    stage = Usd.Stage.Open(str(asset))
    xcache = UsdGeom.XformCache()
    bbcache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), PURPOSES)

    failures = []
    removed_still_present = [path for path in REMOVED_PATHS if stage.GetPrimAtPath(path)]
    if removed_still_present:
        failures.append(f"legacy L1 prims remain: {removed_still_present}")

    rigid_bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    base_path = "/go2_description/base"
    components = [
        prim
        for prim in stage.GetPrimAtPath(base_path).GetChildren()
        if prim.GetName().startswith(("Head", "Orin"))
    ]
    bad_scale_bodies = []
    for prim in rigid_bodies:
        matrix = xcache.GetLocalToWorldTransform(prim)
        scale = [matrix.GetRow3(i).GetLength() for i in range(3)]
        if max(abs(value - 1.0) for value in scale) > 1e-6:
            bad_scale_bodies.append((str(prim.GetPath()), scale))
    if bad_scale_bodies:
        failures.append(f"non-unit rigid body scale: {bad_scale_bodies}")

    base = stage.GetPrimAtPath(base_path)
    base_mass_api = UsdPhysics.MassAPI(base)
    print("asset:", asset)
    print("removed_paths_still_present:", removed_still_present)
    print("rigid_body_count:", len(rigid_bodies))
    print("base_mass_kg:", float(base_mass_api.GetMassAttr().Get()))
    print("base_com_m:", base_mass_api.GetCenterOfMassAttr().Get())
    print("non_unit_rigid_body_scale:", bad_scale_bodies)
    for prim in components:
        if not prim:
            continue
        path = prim.GetPath()
        bound = bbcache.ComputeWorldBound(prim).ComputeAlignedRange()
        size = bound.GetMax() - bound.GetMin()
        print(
            path,
            "valid=",
            bool(prim),
            "rigid_body_api=",
            prim.HasAPI(UsdPhysics.RigidBodyAPI),
            "mass_api=",
            prim.HasAPI(UsdPhysics.MassAPI),
            "world_size_m=",
            list(size),
        )
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.MassAPI):
            failures.append(f"component root still carries rigid-body/mass API: {path}")

    collision_prims = [prim.GetPath() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    print("collision_api_count:", len(collision_prims))
    print("component_collision_prims:")
    for component in components:
        for prim in Usd.PrimRange(component):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            enabled_attr = prim.GetAttribute("physics:collisionEnabled")
            collision_enabled = enabled_attr.Get() if enabled_attr.IsValid() else True
            print(" ", prim.GetPath(), "collision_enabled=", collision_enabled)
            is_proxy = prim.GetName().endswith("Collision")
            if is_proxy and not collision_enabled:
                failures.append(f"collision proxy is disabled: {prim.GetPath()}")
            if not is_proxy and collision_enabled:
                failures.append(f"raw CAD collision is enabled: {prim.GetPath()}")

    if not components:
        failures.append("no repaired head payload components found under base")
    print("verification:", "PASS" if not failures else "FAIL")
    for failure in failures:
        print("  -", failure)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
