from features import *
from analyze import read, write, shots
import platform, sklearn, scipy

print(platform.platform(), "Python", platform.python_version())
print(
    "torch",
    torch.__version__,
    "torchvision",
    torchvision.__version__,
    "CUDA",
    torch.version.cuda,
)
print(
    "scipy",
    scipy.__version__,
    "scikit-learn",
    sklearn.__version__,
    "numpy",
    np.__version__,
)
print(
    torch.cuda.get_device_name(),
    "VRAM",
    torch.cuda.get_device_properties(0).total_memory // 2**20,
    "MiB",
)
model, pre = weights()
print(
    "RN50 SHA256 verified. Total parameters:",
    sum(p.numel() for p in model.parameters()),
)
print(
    "Visual:",
    sum(p.numel() for p in model.visual.parameters()),
    "text context:",
    model.context_length,
    "vocab:",
    model.vocab_size,
)
print(
    "Transformer layers:",
    len(model.transformer.resblocks),
    "attention heads:",
    model.transformer.resblocks[0].attn.num_heads,
)
print("Torch deterministic algorithms:", torch.are_deterministic_algorithms_enabled())
print("Ready: CUDA tensor check", torch.tensor([1.0], device="cuda").item())
