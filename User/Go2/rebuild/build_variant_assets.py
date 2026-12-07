#!/usr/bin/env python3
"""Build repaired Go2 Orin NX payload variants from the simplified Mid360 asset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent
USER_GO2 = ROOT.parent
TEMPLATE_ASSET = USER_GO2 / "Go2HeadMid360/go2_mid360.usd"
TEMPLATE_PROPS = USER_GO2 / "Go2HeadMid360/Props/instanceable_meshes.usd"
REPORT_PATH = ROOT / "variant_build_report.json"
ORIGINAL_DIR = ROOT / "originals"
ORIGINAL_NX_MID360 = ORIGINAL_DIR / "go2_orin_nx_mid360.pre-v019.usd"
ORIGINAL_NX_D435X2 = ORIGINAL_DIR / "go2_orin_nx_d435x2.pre-v019.usd"
ORIGINAL_DEPENDENCIES = (
    (USER_GO2 / "Go2HeadMid360/go2/configuration.usd", ORIGINAL_DIR / "go2/configuration.usd"),
    (USER_GO2 / "Go2HeadMid360/orin_nx_loader.usd", ORIGINAL_DIR / "orin_nx_loader.usd"),
    (USER_GO2 / "Go2HeadMid360/mid360_loader.usd", ORIGINAL_DIR / "mid360_loader.usd"),
    (USER_GO2 / "Go2HeadMid360/mid360.usd", ORIGINAL_DIR / "mid360.usd"),
    (USER_GO2 / "Go2HeadD435X2/d435x2_loader.usd", ORIGINAL_DIR / "d435x2_loader.usd"),
    (USER_GO2 / "Go2HeadD435X2/d435.usd", ORIGINAL_DIR / "d435.usd"),
    (TEMPLATE_PROPS, ORIGINAL_DIR / "Props/instanceable_meshes.usd"),
)
PURPOSES = [
    UsdGeom.Tokens.default_,
    UsdGeom.Tokens.render,
    UsdGeom.Tokens.proxy,
    UsdGeom.Tokens.guide,
]

COMPONENT_SPECS = {
    "orin_nx": {
        "name": "OrinNxLoader",
        "old_path": "/go2_description/orin_nx_loader",
        "placement_asset": ORIGINAL_NX_MID360,
        "source_asset": USER_GO2 / "Go2HeadMid360/orin_nx_loader.usd",
        "source_root": "/orin_nx_loader",
        "source_prim": "/orin_nx_loader/orin_nx_loader",
        "output_file": "orin_nx_loader.usd",
        "collision_name": "OrinNxCollision",
    },
    "mid360_loader": {
        "name": "HeadMid360Loader",
        "old_path": "/go2_description/head_mid360_loader",
        "placement_asset": ORIGINAL_NX_MID360,
        "source_asset": USER_GO2 / "Go2HeadMid360/mid360_loader.usd",
        "source_root": "/mid360_loader",
        "source_prim": "/mid360_loader/mid360_loader",
        "output_file": "mid360_loader.usd",
        "collision_name": "Mid360MountCollision",
    },
    "mid360": {
        "name": "HeadMid360",
        "old_path": "/go2_description/head_mid360",
        "placement_asset": ORIGINAL_NX_MID360,
        "source_asset": USER_GO2 / "Go2HeadMid360/mid360.usd",
        "source_root": "/mid360",
        "source_prim": "/mid360/mid360",
        "output_file": "mid360.usd",
        "collision_name": "Mid360SensorCollision",
    },
    "d435_loader": {
        "name": "HeadD435X2Loader",
        "old_path": "/go2_description/head_d435_loader",
        "placement_asset": ORIGINAL_NX_D435X2,
        "source_asset": USER_GO2 / "Go2HeadD435X2/d435x2_loader.usd",
        "source_root": "/d435x2_loader",
        "source_prim": "/d435x2_loader/d435x2_loader",
        "output_file": "d435x2_loader.usd",
        "collision_name": "D435X2MountCollision",
    },
    "d435_cam0": {
        "name": "HeadD435Cam0",
        "old_path": "/go2_description/head_d435/cam0",
        "placement_asset": ORIGINAL_NX_D435X2,
        "source_asset": USER_GO2 / "Go2HeadD435X2/d435.usd",
        "source_root": "/d435",
        "source_prim": "/d435/d435",
        "output_file": "d435.usd",
        "collision_name": "CameraCollision",
    },
    "d435_cam1": {
        "name": "HeadD435Cam1",
        "old_path": "/go2_description/head_d435/cam1",
        "placement_asset": ORIGINAL_NX_D435X2,
        "source_asset": USER_GO2 / "Go2HeadD435X2/d435.usd",
        "source_root": "/d435",
        "source_prim": "/d435/d435",
        "output_file": "d435.usd",
        "collision_name": "CameraCollision",
    },
}

VARIANTS = {
    "nx_mid360": {
        "official_asset": USER_GO2 / "Go2HeadMid360/go2_orin_nx_mid360.usd",
        "source_old_asset": ORIGINAL_NX_MID360,
        "rebuilt_stem": "go2_orin_nx_mid360",
        "official_stem": "go2_orin_nx_mid360",
        "official_dir": USER_GO2 / "Go2HeadMid360",
        "remove_paths": (),
        "components": ("orin_nx",),
        "mass_adjustments": (
            ("orin_nx", 1.0),
        ),
    },
    "nx_d435x2": {
        "official_asset": USER_GO2 / "Go2HeadD435X2/go2_orin_nx_d435x2.usd",
        "source_old_asset": ORIGINAL_NX_D435X2,
        "rebuilt_stem": "go2_orin_nx_d435x2",
        "official_stem": "go2_orin_nx_d435x2",
        "official_dir": USER_GO2 / "Go2HeadD435X2",
        "remove_paths": (
            "/go2_description/base/HeadMid360Loader",
            "/go2_description/base/HeadMid360",
        ),
        "components": ("orin_nx", "d435_loader", "d435_cam0", "d435_cam1"),
        "mass_adjustments": (
            ("orin_nx", 1.0),
            ("d435_loader", 1.0),
            ("d435_cam0", 1.0),
            ("d435_cam1", 1.0),
            ("mid360_loader", -1.0),
            ("mid360", -1.0),
        ),
    },
}


def component_local_bounds(component: dict[str, Path | str]) -> tuple[Gf.Vec3d, Gf.Vec3d, float]:
    """Return bounds and mass in the component root's local millimeter frame."""
    if not component["source_asset"].is_file():
        raise FileNotFoundError(component["source_asset"])
    stage = Usd.Stage.Open(str(component["source_asset"]))
    source_prim = stage.GetPrimAtPath(str(component["source_root"]))
    if not source_prim:
        raise ValueError(f"Missing component source root: {component['source_root']}")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), PURPOSES).ComputeLocalBound(source_prim)
    aligned = bounds.ComputeAlignedRange()
    mass_api = UsdPhysics.MassAPI(source_prim)
    mass = mass_api.GetMassAttr().Get()
    if mass is None or not float(mass) > 0.0:
        raise ValueError(f"Invalid component mass for {component['source_root']}: {mass}")
    return aligned.GetMin(), aligned.GetMax(), float(mass)


def ensure_original_backups() -> None:
    """Preserve pre-rebuild assets once so repeat builds use stable placements."""
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS.values():
        official_asset = variant["official_asset"]
        backup_asset = variant["source_old_asset"]
        if not backup_asset.is_file():
            if not official_asset.is_file():
                raise FileNotFoundError(f"Neither source nor backup asset exists: {official_asset}")
            shutil.copy2(official_asset, backup_asset)
    for source, destination in ORIGINAL_DEPENDENCIES:
        if destination.is_file():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, destination)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def component_placement(
    template_stage: Usd.Stage,
    component: dict[str, Path | str],
) -> tuple[Gf.Vec3d, Gf.Vec3d, float]:
    """Calculate component bounds, COM, and local matrix under the repaired base."""
    minimum, maximum, mass = component_local_bounds(component)
    old_stage = Usd.Stage.Open(str(component["placement_asset"]))
    old_prim = old_stage.GetPrimAtPath(str(component["old_path"]))
    if not old_prim:
        raise ValueError(f"Missing old placement prim: {component['old_path']}")
    old_world = UsdGeom.XformCache().GetLocalToWorldTransform(old_prim)
    template_base = template_stage.GetPrimAtPath("/go2_description/base")
    base_world_inverse = UsdGeom.XformCache().GetLocalToWorldTransform(template_base).GetInverse()
    local_matrix = base_world_inverse * old_world
    local_center_mm = (minimum + maximum) * 0.5
    com_base = local_matrix.Transform(local_center_mm)
    return local_center_mm, com_base, mass


def disable_raw_collisions(stage: Usd.Stage, component_path: str) -> list[str]:
    """Disable source CAD collisions while preserving their visual geometry."""
    disabled = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(component_path)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        enabled = prim.GetAttribute("physics:collisionEnabled")
        if not enabled.IsValid():
            enabled = prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool)
        enabled.Set(False)
        disabled.append(str(prim.GetPath()))
    return disabled


def strip_redundant_props_uvs(props_path: Path) -> dict[str, object]:
    """Remove invalid UV face variables from constant-color visual meshes."""
    stage = Usd.Stage.Open(str(props_path))
    cleaned_meshes = []
    removed_attributes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh_removed = []
        for attribute in list(prim.GetAuthoredAttributes()):
            if not attribute.GetName().startswith("primvars:st"):
                continue
            mesh_removed.append(attribute.GetName())
            prim.RemoveProperty(attribute.GetName())
        if mesh_removed:
            cleaned_meshes.append(str(prim.GetPath()))
            removed_attributes.extend(f"{prim.GetPath()}.{name}" for name in mesh_removed)
    stage.GetRootLayer().Save()
    return {
        "cleaned_meshes": cleaned_meshes,
        "removed_attributes": removed_attributes,
    }


def add_component(
    stage: Usd.Stage,
    component: dict[str, Path | str],
    local_matrix: Gf.Matrix4d,
    minimum: Gf.Vec3d,
    maximum: Gf.Vec3d,
) -> tuple[str, str, list[str]]:
    """Add one component reference and a component-local collision proxy."""
    component_path = f"/go2_description/base/{component['name']}"
    prim = UsdGeom.Xform.Define(stage, component_path).GetPrim()
    prim.GetReferences().AddReference(f"./{component['output_file']}", Sdf.Path(str(component["source_prim"])))
    prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    prim.RemoveAPI(UsdPhysics.MassAPI)
    prim.RemoveAPI(UsdPhysics.CollisionAPI)
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(local_matrix)

    disabled_paths = disable_raw_collisions(stage, component_path)
    collision_path = f"{component_path}/{component['collision_name']}"
    collision = UsdGeom.Cube.Define(stage, collision_path)
    collision.GetSizeAttr().Set(1.0)
    collision_xform = UsdGeom.Xformable(collision)
    collision_xform.AddTranslateOp().Set((minimum + maximum) * 0.5)
    collision_xform.AddScaleOp().Set(maximum - minimum)
    UsdGeom.Imageable(collision).GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
    return component_path, collision_path, disabled_paths


def _quaternion_matrix(quaternion: Gf.Quatd) -> np.ndarray:
    """Convert a quaternion to a 3x3 rotation matrix."""
    return np.array(Gf.Matrix3d(Gf.Rotation(quaternion)), dtype=float)


def _matrix_quaternion(matrix: np.ndarray) -> Gf.Quatf:
    """Convert a proper 3x3 rotation matrix to a quaternion."""
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.array([w, x, y, z], dtype=float)
    quaternion /= np.linalg.norm(quaternion)
    return Gf.Quatf(*(float(value) for value in quaternion))


def _point_mass_inertia(mass: float, point: Gf.Vec3d, origin: Gf.Vec3d) -> np.ndarray:
    """Return a point mass inertia tensor about the requested origin."""
    offset = np.array(point - origin, dtype=float)
    return mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))


def update_base_mass(
    stage: Usd.Stage,
    mass_adjustments: list[tuple[Gf.Vec3d, float]],
) -> dict[str, object]:
    """Merge component payload masses into the base body and update its inertia."""
    base = stage.GetPrimAtPath("/go2_description/base")
    mass_api = UsdPhysics.MassAPI(base)
    base_mass = float(mass_api.GetMassAttr().Get())
    base_com = Gf.Vec3d(mass_api.GetCenterOfMassAttr().Get())
    diagonal = np.array(mass_api.GetDiagonalInertiaAttr().Get(), dtype=float)
    principal_quaternion = Gf.Quatd(mass_api.GetPrincipalAxesAttr().Get())
    rotation = _quaternion_matrix(principal_quaternion)
    base_inertia = rotation @ np.diag(diagonal) @ rotation.T

    total_mass = base_mass + sum(mass for _, mass in mass_adjustments)
    if total_mass <= 0.0:
        raise ValueError(f"Merged base mass must be positive, got {total_mass}")
    weighted_com = base_com * base_mass
    for com, mass in mass_adjustments:
        weighted_com += com * mass
    merged_com = Gf.Vec3d(weighted_com / total_mass)

    merged_inertia = base_inertia + _point_mass_inertia(base_mass, base_com, merged_com)
    for com, mass in mass_adjustments:
        merged_inertia += _point_mass_inertia(mass, com, merged_com)

    eigenvalues, eigenvectors = np.linalg.eigh(merged_inertia)
    eigenvalues = np.maximum(eigenvalues, 1.0e-12)
    if np.linalg.det(eigenvectors) < 0.0:
        eigenvectors[:, 0] *= -1.0
    principal_quaternion = _matrix_quaternion(eigenvectors)

    mass_api.GetMassAttr().Set(total_mass)
    mass_api.GetCenterOfMassAttr().Set(merged_com)
    mass_api.GetDiagonalInertiaAttr().Set(Gf.Vec3d(*eigenvalues.tolist()))
    mass_api.GetPrincipalAxesAttr().Set(principal_quaternion)
    return {
        "source_base_mass_kg": base_mass,
        "source_base_com_m": list(base_com),
        "source_base_diagonal_inertia": diagonal.tolist(),
        "merged_base_mass_kg": total_mass,
        "merged_base_com_m": list(merged_com),
        "merged_base_diagonal_inertia": eigenvalues.tolist(),
        "merged_base_principal_axes": [
            principal_quaternion.GetReal(),
            *principal_quaternion.GetImaginary(),
        ],
        "mass_adjustments": [
            {
                "com_m": list(com),
                "mass_kg": mass,
            }
            for com, mass in mass_adjustments
        ],
    }


def prepare_output_dir(variant: dict[str, object]) -> tuple[Path, Path]:
    """Create an isolated staging directory with all relative dependencies."""
    output_dir = ROOT / "rebuilt" / str(variant["rebuilt_stem"])
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "Props").mkdir(parents=True)
    shutil.copy2(TEMPLATE_PROPS, output_dir / "Props/instanceable_meshes.usd")

    copied_files = set()
    for component_key in set(variant["components"]) | {"mid360_loader", "mid360"}:
        component = COMPONENT_SPECS[component_key]
        if component["output_file"] in copied_files:
            continue
        shutil.copy2(component["source_asset"], output_dir / component["output_file"])
        copied_files.add(component["output_file"])
    return output_dir, output_dir / f"{variant['rebuilt_stem']}.usd"


def build_variant(variant_key: str) -> dict[str, object]:
    """Build one repaired asset and return its report data."""
    variant = VARIANTS[variant_key]
    output_dir, output_asset = prepare_output_dir(variant)
    shutil.copy2(TEMPLATE_ASSET, output_asset)
    stage = Usd.Stage.Open(str(output_asset))
    for path in variant["remove_paths"]:
        stage.RemovePrim(path)
    visual_cleanup = strip_redundant_props_uvs(output_dir / "Props/instanceable_meshes.usd")

    component_reports = []
    mass_adjustments = []
    for component_key in variant["components"]:
        component = COMPONENT_SPECS[component_key]
        minimum, maximum, mass = component_local_bounds(component)
        placement_stage = Usd.Stage.Open(str(component["placement_asset"]))
        old_prim = placement_stage.GetPrimAtPath(str(component["old_path"]))
        local_center, com_base, _ = component_placement(stage, component)
        old_world = UsdGeom.XformCache().GetLocalToWorldTransform(old_prim)
        base_world_inverse = UsdGeom.XformCache().GetLocalToWorldTransform(
            stage.GetPrimAtPath("/go2_description/base")
        ).GetInverse()
        component_path, collision_path, disabled_paths = add_component(
            stage,
            component,
            base_world_inverse * old_world,
            minimum,
            maximum,
        )
        component_reports.append(
            {
                "key": component_key,
                "path": component_path,
                "reference": f"./{component['output_file']}",
                "source_prim": component["source_prim"],
                "mass_kg": mass,
                "com_in_base_m": list(com_base),
                "local_center_mm": list(local_center),
                "local_size_mm": list(maximum - minimum),
                "collision_proxy": collision_path,
                "disabled_raw_collisions": disabled_paths,
            }
        )

    for component_key, mass_sign in variant["mass_adjustments"]:
        component = COMPONENT_SPECS[component_key]
        _, com_base, mass = component_placement(stage, component)
        mass_adjustments.append((com_base, mass * mass_sign))
    mass_report = update_base_mass(stage, mass_adjustments)

    stage.GetRootLayer().customLayerData["go2VariantRebuild"] = {
        "variant": variant_key,
        "template": str(TEMPLATE_ASSET),
        "sourceOldAsset": str(variant["source_old_asset"]),
        "removedPaths": list(variant["remove_paths"]),
        "massPolicy": "merge component payloads into base; disable independent component rigid bodies",
    }
    stage.GetRootLayer().Save()

    return {
        "variant": variant_key,
        "rebuilt_asset": str(output_asset),
        "official_asset": str(variant["official_dir"] / f"{variant['official_stem']}.usd"),
        "template_asset": str(TEMPLATE_ASSET),
        "source_old_asset": str(variant["source_old_asset"]),
        "source_old_sha256": sha256(variant["source_old_asset"]),
        "removed_paths": list(variant["remove_paths"]),
        "visual_cleanup": visual_cleanup,
        "components": component_reports,
        "mass_update": mass_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=(*VARIANTS.keys(), "all"),
        default="all",
        help="Variant to rebuild.",
    )
    args = parser.parse_args()
    ensure_original_backups()
    selected = VARIANTS.keys() if args.variant == "all" else (args.variant,)
    report = {
        "template_asset": str(TEMPLATE_ASSET),
        "variants": [build_variant(variant_key) for variant_key in selected],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
