"""Record reference results from the original NeDO code for tests/selftest.cpp.

    python tools/make_reference.py path/to/nedo path/to/checkpoint.pt tests/reference.txt

Runs NeDO's own solver on the CPU (Warp + PyTorch), so it needs NeDO's Python environment.
"""
import math
import sys
from dataclasses import replace
import numpy as np
import torch
import warp as wp

sys.path.insert(0, sys.argv[1])
from nedo import warp_utils
from nedo.config import (Material, PhysicsConfig, SolverConfig, TetMaterial, inference_weights, load_checkpoint)
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.fused import FusedOptimizer
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.solver.solver import Solver
from nedo.state import ContactPairs, ContactSnapshot, Control, State

FusedOptimizer.supports = staticmethod(lambda network: False)   # the fused kernel is GPU-only


def launch_on_cpu(self, kernel, count, inputs, *, device=None):   # the original caches launches per CUDA stream
    wp.launch(kernel, count, inputs=[warp_utils._to_warp_arg(v) for v in inputs], device="cpu")


warp_utils.KernelLauncher.launch = launch_on_cpu


def point_segment(p, a, b):
    d = b - a
    t = (((p - a) * d).sum(-1) / (d * d).sum(-1)).clamp(0, 1)
    return (p - a - t[..., None] * d).norm(dim=-1)


def point_triangle(p, a, b, c):
    n = torch.linalg.cross(b - a, c - a)
    area = (n * n).sum(-1)
    v = (torch.linalg.cross(p - a, c - a) * n).sum(-1) / area
    w = (torch.linalg.cross(b - a, p - a) * n).sum(-1) / area
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    plane = ((p - a) * n).sum(-1).abs() / area.sqrt()
    rim = torch.minimum(point_segment(p, a, b), torch.minimum(point_segment(p, b, c), point_segment(p, c, a)))
    return torch.where(inside, plane, rim)


def segment_segment(a, b, c, d):
    u, v, r = b - a, d - c, a - c
    uu, vv, uv, ur, vr = (u * u).sum(-1), (v * v).sum(-1), (u * v).sum(-1), (u * r).sum(-1), (v * r).sum(-1)
    den = uu * vv - uv * uv
    s, t = (uv * vr - ur * vv) / den, (uu * vr - uv * ur) / den
    inside = (den > 1e-12 * uu * vv) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    ends = torch.stack((point_segment(a, c, d), point_segment(b, c, d), point_segment(c, a, b), point_segment(d, a, b))).amin(0)
    return torch.where(inside, (r + s[..., None] * u - t[..., None] * v).norm(dim=-1), ends)


def brute_force_detect(self, reference):   # NeDO's spatial hashes are GPU-only: test every pair instead
    reference = reference.detach().contiguous().clone()
    x, m = reference.double(), self.model
    f, e, nv, nf, ne = m.faces, m.edges, len(x), len(m.faces), len(m.edges)
    vt = torch.zeros((nv, nf), dtype=torch.bool)
    ee = torch.zeros((ne, ne), dtype=torch.bool)
    for i in m.faces.unique().tolist():
        vt[i] = point_triangle(x[i], x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]) < self.config.query_radius
    for i in range(ne):
        ee[i, i + 1:] = segment_segment(x[e[i, 0]], x[e[i, 1]], x[e[i + 1:, 0]], x[e[i + 1:, 1]]) < self.config.query_radius
    vt.view(-1)[m.vertex_triangle_filter] = False
    ee.view(-1)[m.edge_edge_filter] = False
    v, t = vt.nonzero().int().T
    a, b = ee.nonzero().int().T
    return ContactSnapshot(reference, ContactPairs(v.contiguous(), t.contiguous(), a.contiguous(), b.contiguous()))


Solver.detect = brute_force_detect
weights = inference_weights(load_checkpoint(sys.argv[2]))
network = LearnedOptimizer(**weights["config"]["network"]).eval()
network.load_state_dict(weights["network"])
out = open(sys.argv[3], "w")


def put(name, values, fmt="%.9g"):
    values = np.asarray(values).reshape(-1)
    out.write(f"{name} {len(values)}\n" + " ".join(fmt % v for v in values) + "\n")


def grid(n, size):
    u = np.linspace(-size / 2, size / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    vertices = np.stack((x, np.zeros_like(x), z), -1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    return vertices, np.concatenate((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)))


def box(n, h):
    index = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    vertices = np.indices(index.shape).reshape(3, -1).T * h
    tets = []
    from itertools import permutations, product
    for cell in product(range(n), repeat=3):
        for order in permutations(range(3)):
            c = list(cell); t = [index[tuple(c)]]
            for axis in order:
                c[axis] += 1; t.append(index[tuple(c)])
            d = vertices[t[1:]] - vertices[t[0]]
            if np.linalg.det(d) < 0: t[1], t[2] = t[2], t[1]
            tets.append(t)
    return np.ascontiguousarray(vertices), np.array(tets)


def rollout(name, model, kind, elements, start, pinned, config, iterations_scale, record):
    solver = Solver(model, network, torch.empty((0, 3), dtype=torch.long), config=config)
    start = torch.tensor(start, dtype=torch.float32)
    state = State(start.clone(), torch.zeros_like(start))
    empty = torch.empty((0, 3))
    targets = start[pinned.nonzero().flatten()] if pinned.any() else None
    put("rest", model.rest.numpy()); put("start", start.numpy()); put(kind, elements, "%d"); put("pinned", pinned.numpy(), "%d")
    put("record", record, "%d")
    with torch.no_grad():
        for step in range(1, max(record) + 1):
            solver.step(state, Control(empty, empty, pin_targets=targets), compute_energy=False)
            if step in record:
                put("positions", state.positions.numpy())
    drop = start[:, 1].min() - state.positions[:, 1].min()
    pairs = state.collision_snapshot.contacts if state.collision_snapshot else None
    print(name, "drop", float(drop), "pairs", None if pairs is None else (len(pairs.vertex_ids), len(pairs.edge_a)))


# 1. The network alone, three consecutive evaluations.
rng = np.random.default_rng(1)
v, f = grid(6, 0.1)
model = ModelBuilder(torch.tensor(v, dtype=torch.float32), torch.tensor(f)).build(Material(), PhysicsConfig())
pinned = torch.zeros(len(v), dtype=torch.bool); pinned[[0, 5]] = True
loops = torch.arange(len(v)).expand(2, -1)
graph = MeshGraph.build(torch.cat((model.edges.T, model.edges.T.flip(0), loops), 1), len(v))
history = network.initial_history(torch.zeros(1, len(v), 3))
put("rest", v); put("faces", f, "%d"); put("pinned", pinned.numpy(), "%d")
with torch.no_grad():
    for k in range(3):
        g = torch.tensor(rng.normal(0, 0.1 * 4.0 ** k, (1, len(v), 3)), dtype=torch.float32)
        update, history = network(gradient=g, history=history, pinned=pinned, graph=graph)
        put("gradient", g.numpy()); put("update", update.numpy()); put("log_scale", history.log_scale.numpy())

record = [1, 5, 20, 60]
config = SolverConfig(iterations=20, cuda_graph=False, reuse_contacts=True, dat=True, collision_backend="counting")

# 2. A sheet folded over on itself, one edge pinned: stretch, bend, contact, friction, DAT, pins.
v, f = grid(15, 0.28)
start = v.copy()
half = v[:, 0] > 0
start[half, 0] = -v[half, 0]; start[half, 1] = 0.004 + 0.06 * v[half, 0]
start[~half, 1] = -0.06 * np.abs(v[~half, 0])
pinned = torch.tensor(np.isclose(v[:, 0], v[:, 0].min()))
model = ModelBuilder(torch.tensor(v, dtype=torch.float32), torch.tensor(f), pinned=pinned).build(Material(), PhysicsConfig(), filter_rings=2)
rollout("fold", model, "faces", f, start, pinned, config, 1, record)

# 3. A soft block hanging from one side: tetrahedra and pins.
v, t = box(4, 0.025)
pinned = torch.tensor(np.isclose(v[:, 0], 0))
model = TetModelBuilder(torch.tensor(v, dtype=torch.float32), torch.tensor(t), pinned=pinned).build(TetMaterial(young_modulus=30000.0), PhysicsConfig())
rollout("block", model, "tets", t, v, pinned, config, 1, record)
out.close()
