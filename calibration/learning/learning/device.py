"""Select the requested JAX backend and fail closed on unknown workers."""

import jax

from . import require


def supported_gpu(name, arch):
    return arch == "gfx950" and (
        "MI355" in name.upper() or name == "AMD Radeon Graphics"
    )


def setup(rocm, record):
    devices = jax.local_devices()
    d = devices[0]
    if rocm:
        version = d.client.platform_version
        require(
            len(devices) == 1 and d.platform == "gpu" and "rocm" in version.lower(),
            "need one ROCm GPU",
        )
        arch = str(getattr(d, "compute_capability", "")).split(":")[0]
        require(supported_gpu(d.device_kind, arch), "unexpected device")
        record.update(gpu=d.device_kind, arch=arch, hip=version, visible=1)
    else:
        require(d.platform == "cpu", "select JAX_PLATFORMS=cpu for CPU runs")
    record.update(jax=jax.__version__, device="rocm" if rocm else "cpu")
    return d
