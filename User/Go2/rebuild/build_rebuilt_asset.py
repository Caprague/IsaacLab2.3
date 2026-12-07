#!/usr/bin/env python3
"""Build a temporary Go2 Mid360 asset from the native Go2 USD."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent
NATIVE_ASSET = Path(
    "/home/robot/Isaac/Assets5.1/Assets/Isaac/5.1/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
)
NATIVE_PROPS = NATIVE_ASSET.parent / "Props/instanceable_meshes.usd"
OLD_ASSET = Path("/home/robot/Isaac/IsaacLab2.3/User/Go2/Go2HeadMid360/go2_mid360.usd")
OUTPUT_ASSET = ROOT / "rebuilt/go2_mid360_rebuilt.usd"
OUTPUT_PROPS = ROOT / "rebuilt/Props/instanceable_meshes.usd"
REPORT_PATH = ROOT / "build_report.json"

REMOVE_PATHS = (
    "/go2_description/Head_upper",
    "/go2_description/Head_lower",
    "/go2_description/base/radar",
    "/go2_description/base/Head_upper_joint",
)

COMPONENTS = (
    {
        "name": "HeadMid360Loader",
        "old_path": "/go2_description/head_mid360_loader",
        "reference": "../components/mid360_loader.usd",
        "source_prim": "/mid360_loader/mid360_loader",
    },
    {
        "name": "HeadMid360",
        "old_path": "/go2_description/head_mid360",
        "reference": "../components/mid360.usd",
        "source_prim": "/mid360/mid360",
    },
)


def remove_from_layer(layer_path: Path, paths: tuple[str, ...]) -> None:
    """Remove prim specs directly from a layer and save it."""
    stage = Usd.Stage.Open(str(layer_path))
    for path in paths:
        stage.RemovePrim(path)
    stage.GetRootLayer().Save()


def ordered_component_transforms() -> dict[str, Gf.Matrix4d]:
    """Read the existing component placement from the old composed asset."""
    old_stage = Usd.Stage.Open(str(OLD_ASSET))
    old_cache = UsdGeom.XformCache()
    return {
        component["name"]: old_cache.GetLocalToWorldTransform(
            old_stage.GetPrimAtPath(component["old_path"])
        )
        for component in COMPONENTS
    }


def component_mass_com_and_bounds(
    component: dict[str, str],
) -> tuple[float, Gf.Vec3d, Gf.Vec3d, Gf.Vec3d]:
    """Read component mass and estimate its COM and collision envelope."""
    old_stage = Usd.Stage.Open(str(OLD_ASSET))
    old_prim = old_stage.GetPrimAtPath(component["old_path"])
    mass = float(UsdPhysics.MassAPI(old_prim).GetMassAttr().Get())
    purposes = [
        UsdGeom.Tokens.default_,
        UsdGeom.Tokens.render,
        UsdGeom.Tokens.proxy,
        UsdGeom.Tokens.guide,
    ]
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes).ComputeWorldBound(old_prim).ComputeAlignedRange()
    return mass, (bounds.GetMin() + bounds.GetMax()) * 0.5, bounds.GetMin(), bounds.GetMax()


def add_component(
    stage: Usd.Stage,
    name: str,
    reference: str,
    source_prim: str,
    local_matrix: Gf.Matrix4d,
) -> str:
    """Attach only a component's geometry subtree beneath base."""
    path = f"/go2_description/base/{name}"
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    prim.GetReferences().AddReference(reference, Sdf.Path(source_prim))
    prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    prim.RemoveAPI(UsdPhysics.MassAPI)
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(local_matrix)
    collision_prim = stage.GetPrimAtPath(f"{path}/tn__aaa0ab9")
    collision_prim.GetAttribute("physics:collisionEnabled").Set(False)
    return path


def add_collision_envelope(
    stage: Usd.Stage,
) -> tuple[str, str]:
    """Add component-local colliders so they inherit the installation orientation."""
    mount_path = "/go2_description/base/HeadMid360Loader/Mid360MountCollision"
    mount = UsdGeom.Cube.Define(stage, mount_path)
    mount.GetSizeAttr().Set(1.0)
    mount_xform = UsdGeom.Xformable(mount)
    mount_xform.AddTranslateOp().Set(Gf.Vec3d(-5.7, 0.0, 10.0))
    mount_xform.AddScaleOp().Set(Gf.Vec3d(112.0, 92.0, 78.0))
    UsdGeom.Imageable(mount).GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(mount.GetPrim())

    sensor_path = "/go2_description/base/HeadMid360/Mid360SensorCollision"
    sensor = UsdGeom.Cylinder.Define(stage, sensor_path)
    sensor.GetRadiusAttr().Set(36.4)
    sensor.GetHeightAttr().Set(60.1)
    sensor.GetAxisAttr().Set(UsdGeom.Tokens.y)
    UsdGeom.Xformable(sensor).AddTranslateOp().Set(Gf.Vec3d(3.73, 8.32, 0.0))
    UsdGeom.Imageable(sensor).GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(sensor.GetPrim())
    return mount_path, sensor_path


def strip_original_l1_visual(props_path: Path) -> dict[str, int]:
    """Remove disconnected original L1 head geometry from the merged base mesh."""
    stage = Usd.Stage.Open(str(props_path))
    mesh_prim = stage.GetPrimAtPath("/go2_description/base/visuals/mesh_0")
    mesh = UsdGeom.Mesh(mesh_prim)
    points = list(mesh.GetPointsAttr().Get())
    normals = list(mesh.GetNormalsAttr().Get())
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    if not all(count == 3 for count in counts):
        raise ValueError("Expected a triangulated base visual mesh.")
    if indices != list(range(len(indices))):
        raise ValueError("Expected per-triangle vertices in the merged base visual mesh.")

    parent = list(range(len(points)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    weld_indices: dict[tuple[float, float, float], int] = {}
    vertex_weld_ids = []
    for point in points:
        key = tuple(round(float(value), 6) for value in point)
        vertex_weld_ids.append(weld_indices.setdefault(key, len(weld_indices)))

    face_count = len(counts)
    for face_index in range(face_count):
        a, b, c = indices[3 * face_index : 3 * face_index + 3]
        union(vertex_weld_ids[a], vertex_weld_ids[b])
        union(vertex_weld_ids[b], vertex_weld_ids[c])

    bounds: dict[int, list[float]] = {}
    for face_index in range(face_count):
        corners = indices[3 * face_index : 3 * face_index + 3]
        root = find(vertex_weld_ids[corners[0]])
        if root not in bounds:
            bounds[root] = [float("inf"), float("inf"), float("inf"), float("-inf"), float("-inf"), float("-inf")]
        for corner in corners:
            point = points[corner]
            for axis in range(3):
                bounds[root][axis] = min(bounds[root][axis], float(point[axis]))
                bounds[root][axis + 3] = max(bounds[root][axis + 3], float(point[axis]))

    removed_roots = set()
    for root, values in bounds.items():
        minimum = values[:3]
        maximum = values[3:]
        size = [maximum[axis] - minimum[axis] for axis in range(3)]
        center_x = 0.5 * (minimum[0] + maximum[0])
        center_z = 0.5 * (minimum[2] + maximum[2])
        if minimum[0] > 0.215 and center_x > 0.24 and center_z < 0.06 and max(size) < 0.13:
            removed_roots.add(root)

    keep_faces = []
    old_to_new_face = {}
    kept_corners = []
    for face_index in range(face_count):
        corners = indices[3 * face_index : 3 * face_index + 3]
        root = find(vertex_weld_ids[corners[0]])
        if root in removed_roots:
            continue
        old_to_new_face[face_index] = len(keep_faces)
        keep_faces.append(face_index)
        kept_corners.extend(corners)

    for subset in UsdGeom.Subset.GetGeomSubsets(mesh):
        old_subset_faces = list(subset.GetIndicesAttr().Get())
        new_subset_faces = [old_to_new_face[index] for index in old_subset_faces if index in old_to_new_face]
        subset.GetIndicesAttr().Set(new_subset_faces)

    # The imported meshes use export-only UV arrays but all materials are constant-color.
    cleaned_uv_meshes = []
    for visual_prim in stage.Traverse():
        if not visual_prim.IsA(UsdGeom.Mesh):
            continue
        removed_uv = False
        for attribute in list(visual_prim.GetAuthoredAttributes()):
            if attribute.GetName().startswith("primvars:st"):
                visual_prim.RemoveProperty(attribute.GetName())
                removed_uv = True
        if removed_uv:
            cleaned_uv_meshes.append(str(visual_prim.GetPath()))

    new_points = [points[index] for index in kept_corners]
    new_normals = [normals[index] for index in kept_corners]
    mesh.GetPointsAttr().Set(new_points)
    mesh.GetNormalsAttr().Set(new_normals)
    mesh.GetFaceVertexCountsAttr().Set([3] * len(keep_faces))
    mesh.GetFaceVertexIndicesAttr().Set(list(range(len(kept_corners))))
    minimum = [min(float(point[axis]) for point in new_points) for axis in range(3)]
    maximum = [max(float(point[axis]) for point in new_points) for axis in range(3)]
    mesh.GetExtentAttr().Set([minimum, maximum])
    stage.GetRootLayer().Save()
    return {
        "removed_components": len(removed_roots),
        "removed_faces": face_count - len(keep_faces),
        "remaining_faces": len(keep_faces),
        "cleaned_uv_meshes": cleaned_uv_meshes,
    }


def main() -> None:
    OUTPUT_PROPS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(NATIVE_ASSET, OUTPUT_ASSET)
    shutil.copy2(NATIVE_PROPS, OUTPUT_PROPS)
    remove_from_layer(OUTPUT_ASSET, REMOVE_PATHS)

    stage = Usd.Stage.Open(str(OUTPUT_ASSET))
    new_cache = UsdGeom.XformCache()
    old_transforms = ordered_component_transforms()
    base_world_inverse = new_cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath("/go2_description/base")
    ).GetInverse()

    component_data = []
    component_mass = 0.0
    weighted_com = Gf.Vec3d(0.0)
    for component in COMPONENTS:
        old_world = old_transforms[component["name"]]
        new_path = add_component(
            stage,
            component["name"],
            component["reference"],
            component["source_prim"],
            base_world_inverse * old_world,
        )
        mass, world_com, component_min, component_max = component_mass_com_and_bounds(component)
        component_mass += mass
        weighted_com += world_com * mass
        component_data.append(
            {
                "path": new_path,
                "reference": component["reference"],
                "source_prim": component["source_prim"],
                "mass_kg": mass,
                "world_com_estimate_m": list(world_com),
            }
        )

    visual_filter = strip_original_l1_visual(OUTPUT_PROPS)
    mount_collision_path, sensor_collision_path = add_collision_envelope(stage)
    base_prim = stage.GetPrimAtPath("/go2_description/base")
    base_mass_api = UsdPhysics.MassAPI(base_prim)
    base_mass = float(base_mass_api.GetMassAttr().Get())
    base_com = Gf.Vec3d(base_mass_api.GetCenterOfMassAttr().Get())

    stage.GetRootLayer().customLayerData["go2Mid360Rebuild"] = {
        "source": "native Go2 plus existing Mid360 component placement",
        "removed": list(REMOVE_PATHS),
        "massPolicy": "mass-neutral replacement for the original L1 radar assembly",
        "componentMassKg": component_mass,
        "mountCollisionProxy": mount_collision_path,
        "sensorCollisionProxy": sensor_collision_path,
        "baseMassKg": base_mass,
        "baseCenterOfMassM": list(base_com),
    }
    stage.GetRootLayer().Save()

    report = {
        "output_asset": str(OUTPUT_ASSET),
        "source_old_placement_asset": str(OLD_ASSET),
        "removed_paths": list(REMOVE_PATHS),
        "native_source_asset": str(NATIVE_ASSET),
        "mass_policy": "mass-neutral replacement for the original L1 radar assembly",
        "base_mass_kg": base_mass,
        "base_center_of_mass_m": list(base_com),
        "component_mass_kg": component_mass,
        "modeled_added_mass_kg": 0.0,
        "component_com_estimate_m": list(weighted_com / component_mass),
        "visual_filter": visual_filter,
        "mount_collision_path": mount_collision_path,
        "sensor_collision_path": sensor_collision_path,
        "components": component_data,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
