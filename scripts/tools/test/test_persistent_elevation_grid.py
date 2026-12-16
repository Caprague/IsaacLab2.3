"""Fast sim-free correctness check for PersistentElevationGrid (warp / fusion / dz)."""
import sys, torch
sys.path.insert(0, "/home/robot/Isaac/IsaacLab2.3")
sys.path.insert(0, "/home/robot/Isaac/IsaacLab2.3/rsl_rl")
from rsl_rl.networks.elevation_grid_memory import PersistentElevationGrid

torch.manual_seed(0)
gs, res = 30, 0.1
c = (torch.arange(gs) + 0.5) * res - 0.5 * gs * res
gx = c.view(1, -1).expand(gs, gs)   # x -> columns
gy = c.view(-1, 1).expand(gs, gs)   # y -> rows

def point_map(x, y, h=-0.20):
    """Grid with a single-cell bump at (x, y); everything else is a hole."""
    m = torch.full((1, 1, gs, gs), -3.0)
    i = int(torch.argmin((gy[:, 0] - y).abs()))
    j = int(torch.argmin((gx[0, :] - x).abs()))
    m[0, 0, i, j] = h
    return m

def bump_xy(g):
    w = g.warp_to_current()[0, 0]
    idx = int(w.argmax())
    return float(gx.flatten()[idx]), float(gy.flatten()[idx]), float(w.flatten()[idx])

def fresh_grid(m):
    g = PersistentElevationGrid(batch_size=1, grid_size=gs, resolution=res, device="cpu")
    g.elev.copy_(m)
    g.var.fill_(1e-3)
    return g

logvar = torch.full((1, 1, gs, gs), -6.0)
ok = True

# ---- 1) fusion is stochastic WTA: repeated confident fusions must converge ----
meas = point_map(0.5, 0.0)
f = PersistentElevationGrid(batch_size=1, grid_size=gs, resolution=res, device="cpu")
for _ in range(30):
    f.fuse(meas.clone(), logvar, torch.zeros(1), valid=(meas > -2.5).float())
err = float((f.elev - meas).abs().max())
cov = float((f.elev > -2.5).float().mean())
print(f"[fusion] |map-meas|max={err:.4f} (expect 0) coverage={cov:.3f} (expect 1/900)")
ok &= err < 1e-4 and cov < 0.01

# ---- 2) identity warp is exact (catches transpose / half-cell offset) ----
g = fresh_grid(meas)
ident = torch.allclose(g.warp_to_current()[0, 0], meas[0, 0], atol=1e-6)
print(f"[warp] identity exact: {ident}")
ok &= ident

# seeded bump lands on the nearest cell centre (0.45, -0.05) - reference from there
x0, y0, _ = bump_xy(fresh_grid(meas))
tol = 1.5 * res  # one cell quantization + bilinear spread

# ---- 3) translation: base moves +0.5 m in x ----
g.accumulate_world(torch.tensor([0.5]), torch.tensor([0.0]), torch.tensor([0.0]), dz_w=torch.tensor([0.0]))
x, y, h = bump_xy(g)
print(f"[warp] +0.5 m x -> bump {x0:+.2f}->{x:+.2f} h={h:+.2f} (expect x-0.5)")
ok &= abs((x - (x0 - 0.5))) < tol and abs(y - y0) < 1e-6 and abs(h + 0.20) < 1e-3

# ---- 4) translation: base moves +0.3 m in y -> bump at y = -0.3 ----
g = fresh_grid(meas)
g.accumulate_world(torch.tensor([0.0]), torch.tensor([0.3]), torch.tensor([0.0]), dz_w=torch.tensor([0.0]))
x, y, h = bump_xy(g)
print(f"[warp] +0.3 m y -> bump {y0:+.2f}->{y:+.2f} (expect y-0.3)")
ok &= abs(x - x0) < 1e-6 and abs((y - (y0 - 0.3))) < tol

# ---- 5) yaw: base turns +0.1 rad -> world point (0.5, 0) reads as (0.498, -0.050) ----
g = fresh_grid(meas)
g.accumulate_world(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.1]), dz_w=torch.tensor([0.0]))
x, y, h = bump_xy(g)
rx = x0 * torch.cos(torch.tensor(0.1)) + y0 * torch.sin(torch.tensor(0.1))
ry = -x0 * torch.sin(torch.tensor(0.1)) + y0 * torch.cos(torch.tensor(0.1))
print(f"[warp] +0.1 rad yaw -> bump ({x:+.2f}, {y:+.2f}) (expect ({float(rx):+.2f}, {float(ry):+.2f}))")
ok &= abs(x - float(rx)) < tol and abs(y - float(ry)) < tol

# ---- 6) vertical: base rises 0.05 m -> base-relative height drops by 0.05 ----
g = fresh_grid(meas)
g.accumulate_world(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), dz_w=torch.tensor([0.05]))
x, y, h = bump_xy(g)
print(f"[warp] +0.05 m z -> h={h:+.3f} (expect -0.250)")
ok &= abs(h + 0.25) < 1e-3

# ---- 7) holes stay holes (no border flooding) ----
g = fresh_grid(meas)
g.accumulate_world(torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([0.0]), dz_w=torch.tensor([0.0]))
cov = float((g.warp_to_current() > -2.5).float().mean())
print(f"[warp] coverage after +1.0 m = {cov:.4f} (expect <= 1/900)")
ok &= cov < 0.01

# ---- 8) age: 未再观测的 cell 超过 max_age 后失效 ----
g = PersistentElevationGrid(batch_size=1, grid_size=gs, resolution=res, device="cpu", max_age=3.0)
g.fuse(meas.clone(), logvar, torch.zeros(1), valid=(meas > -2.5).float())
cov0 = float((g.prior_channels()[1] > 0.5).float().mean())
for _ in range(5):  # 5 帧都不再观测到它
    g.fuse(torch.full_like(meas, -3.0), logvar, torch.zeros(1), valid=torch.zeros_like(meas))
cov1 = float((g.prior_channels()[1] > 0.5).float().mean())
print(f"[age] coverage {cov0:.4f} -> {cov1:.4f} after 5 idle fusions (expect 0)")
ok &= cov0 > 0.0 and cov1 == 0.0

# ---- 9) 方差随位移膨胀(先验更"不确定") ----
g = PersistentElevationGrid(batch_size=1, grid_size=gs, resolution=res, device="cpu", warp_var_gain=2.0)
g.elev.fill_(-0.3)
g.var.fill_(1e-4)
v0 = float(g.var.mean())
for _ in range(10):
    g.accumulate_world(torch.tensor([0.05]), torch.tensor([0.0]), torch.tensor([0.0]), dz_w=torch.tensor([0.0]))
v1 = float(g.var.mean())
print(f"[var inflation] {v0:.2e} -> {v1:.2e} (expect growth)")
ok &= v1 > v0 * 2

# ---- 10) 3 通道 crop 形状与取值域 ----
g = PersistentElevationGrid(batch_size=2, grid_size=gs, resolution=res, device="cpu")
g.elev.fill_(-0.3); g.var.fill_(0.01); g.age.fill_(1.0)
c3 = g.crop_3ch()
print(f"[crop3] shape={tuple(c3.shape)} elev~{float(c3[:,0].mean()):+.2f} unc~{float(c3[:,1].mean()):.2f} age~{float(c3[:,2].mean()):.2f}")
ok &= tuple(c3.shape) == (2, 3, 11, 17) and 0.0 <= float(c3[:, 2].min()) and float(c3[:, 2].max()) <= 1.0

print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
