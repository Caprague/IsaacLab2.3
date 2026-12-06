# Temporary Go2 Mid360 rebuild

This directory keeps the IsaacLab-native Go2 asset untouched and builds a
separate `rebuilt/go2_mid360_rebuilt.usd`.

The rebuilt asset:

- starts from the native Go2 USD;
- removes `Head_upper`, `Head_lower`, `base/radar`, and their fixed joints;
- reuses the existing Mid360 mesh assets;
- preserves the existing Mid360 loader and sensor placement;
- removes `RigidBodyAPI` and `MassAPI` from both component roots;
- references only the component geometry subtrees beneath the `base` rigid body;
- disables the raw CAD mesh collisions;
- removes the disconnected original L1 sensor, cover, side plates, and mounting ring
  from the merged base visual mesh;
- uses an installation-aligned mounting Box and a cylindrical sensor-body collider
  authored in the component-local millimeter frames;
- treats Mid360 plus loader as a mass-neutral replacement for the original L1 radar;
- preserves the native `base` mass, COM, principal axes, and inertia.

No trustworthy public L1-plus-protective-cover mass was found in the local
project or online searches. The fallback therefore assumes the original L1
assembly and the Mid360 assembly have equivalent total mass. The component mass
and estimated COM are recorded in `build_report.json` for later refinement.
