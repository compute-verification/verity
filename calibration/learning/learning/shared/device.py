import torch

from ..task import require


def supported_gpu(name, arch):
    # ROCm may expose a generic name in confinement. Verify the allocated
    # accelerator model separately in the scheduler result.
    return arch == "gfx950" and (
        "MI355" in name.upper() or name == "AMD Radeon Graphics"
    )


def setup(rocm, record):
    device = "cuda" if rocm else "cpu"
    if rocm:
        require(
            torch.version.hip and torch.cuda.device_count() == 1, "need one ROCm GPU"
        )
        gpu = torch.cuda.get_device_properties(0)
        arch = getattr(gpu, "gcnArchName", "").split(":")[0]
        record.update(
            gpu=gpu.name,
            arch=arch,
            hip=torch.version.hip,
            total_mib=gpu.total_memory // 2**20,
            visible=torch.cuda.device_count(),
        )
        require(supported_gpu(gpu.name, arch), "unexpected device")
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(1)
    return device
