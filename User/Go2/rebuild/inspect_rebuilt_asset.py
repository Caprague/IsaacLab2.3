#!/usr/bin/env python3
"""Inspect the rebuilt asset's hierarchy, physics APIs, bounds, and mass account."""

from __future__ import annotations

from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "rebuilt/go2_mid360_rebuilt.usd"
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
    stage = Usd.Stage.Open(str(ASSET))
    xcache = UsdGeom.XformCache()
    bbcache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), PURPOSES)

    removed_still_present = [path for path in REMOVED_PATHS if stage.GetPrimAtPath(path)]
    rigid_bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    components = [
        stage.GetPrimAtPath("/go2_description/base/HeadMid360Loader"),
        stage.GetPrimAtPath("/go2_description/base/HeadMid360"),
    ]
    bad_scale_bodies = []
    for prim in rigid_bodies:
        matrix = xcache.GetLocalToWorldTransform(prim)
        scale = [matrix.GetRow3(i).GetLength() for i in range(3)]
        if max(abs(value - 1.0) for value in scale) > 1e-6:
            bad_scale_bodies.append((str(prim.GetPath()), scale))

    base = stage.GetPrimAtPath("/go2_description/base")
    base_mass_api = UsdPhysics.MassAPI(base)
    print("asset:", ASSET)
    print("removed_paths_still_present:", removed_still_present)
    print("rigid_body_count:", len(rigid_bodies))
    print("base_mass_kg:", float(base_mass_api.GetMassAttr().Get()))
    print("base_com_m:", base_mass_api.GetCenterOfMassAttr().Get())
    print("non_unit_rigid_body_scale:", bad_scale_bodies)
    for prim in components:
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

    collision_prims = [prim.GetPath() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    print("collision_api_count:", len(collision_prims))
    for collision_path in (
        "/go2_description/base/HeadMid360Loader/tn__aaa0ab9",
        "/go2_description/base/HeadMid360/tn__aaa0ab9",
        "/go2_description/base/HeadMid360Loader/Mid360MountCollision",
        "/go2_description/base/HeadMid360/Mid360SensorCollision",
    ):
        collision_enabled = stage.GetPrimAtPath(collision_path).GetAttribute(
            "physics:collisionEnabled"
        ).Get()
        print(collision_path, "collision_enabled=", collision_enabled)
    print("head_collision_prims:")
    for path in collision_prims:
        if "HeadMid360" in str(path):
            print(" ", path)


if __name__ == "__main__":
    main()
