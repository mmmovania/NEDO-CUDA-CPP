"""Convert a NeDO checkpoint (.pt) into the flat float32 file this app reads.

    python tools/export_weights.py path/to/nedo/checkpoints/2026-12-28.pt assets/nedo-2026-12-28.bin

Needs PyTorch and NumPy. The app itself needs neither.
"""
import sys
import torch

ORDER = [f"{layer}.{kind}" for layer in (
    "input_encoder.0", "input_encoder.2", "blocks.0.norm1", "blocks.0.projection", "blocks.0.norm2",
    "blocks.0.mlp.0", "blocks.0.mlp.2", "output_norm", "direction_head.0", "direction_head.2",
    "scale_head.0", "scale_head.2") for kind in ("weight", "bias")]

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
network, config = checkpoint["network"], checkpoint["config"]["network"]
if config["width"] != 96 or config["depth"] != 1 or set(network) != set(ORDER):
    sys.exit(f"unsupported network: {config}")
flat = torch.cat([network[name].float().flatten() for name in ORDER])
if flat.numel() != 113574:
    sys.exit(f"unexpected parameter count: {flat.numel()}")
flat.numpy().astype("<f4").tofile(sys.argv[2])
print(f"wrote {flat.numel()} floats to {sys.argv[2]}")
