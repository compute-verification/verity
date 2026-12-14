"""x₁ and γ for p512 at k = 2 from this directory's squaring rates, by `benchmarks/rate_redteam/node_gamma.py`'s formula
(at 6fdc2a021): γ = μ_chip + μ_sample + d/(k·x₁,adv), x₁,adv = x₁/(s·(1 + h)), with
x₁ = 175 at the lanes' 5.13e10 squarings/s (2,092 MHz, scaled to the GPU card's `clock.sm` for the max clock), s a GPU's
squaring rate over 5.13e10 at the same clock, and h the host CPUs' squaring rate over the node's GPUs' (the node file's
`device.count`) at the max clock.

The honest encode squares with the same kernels, so x₁ honest is x₁/s at the best measured form. A rate in cycles is a
warp-squaring a sub-partition: 4 sub-partitions × the GPU card's `sm.count` × 32 lanes a clock. Prints one table a row.
"""

from __future__ import annotations

from pathlib import Path

from verity.hardware.device import load_card, load_node, number

CARD_FILES = Path(__file__).resolve().parents[2] / "calibration/hardware/cards"
NODE_FILES = Path(__file__).resolve().parents[2] / "calibration/hardware/nodes"

NODE = load_node("rtx-pro-6000-server-x8", directory=NODE_FILES, cards_directory=CARD_FILES)
GPU_CARD = load_card(NODE["device"]["sku"], directory=CARD_FILES)
HOST_CARD = load_card(NODE["host"]["sku"], directory=CARD_FILES)

MU = 0.28 + 0.10  # μ_chip + μ_sample, the tracker's
K = 2
X1 = 175.0
REF, REF_MHZ = 5.13e10, 2092.0
MHZ = 2100.0  # the SM clock of this directory's runs (nvidia-smi before and after)
GPUS = int(number(NODE["device"]["count"]))
GPU_MAX = REF * round(float(number(GPU_CARD["clock"]["sm"])) / REF_MHZ, 2)  # clock.sm over REF_MHZ, to two places
D = (1.27, 1.81)
LANES_A_CLOCK = 4 * int(number(GPU_CARD["sm"]["count"])) * 32
HOST_CORES = int(number(HOST_CARD["cpu"]["sockets"])) * int(number(HOST_CARD["cpu"]["cores"]))
TURBO_HZ = float(number(HOST_CARD["clock"]["turbo"]) * 10 ** 9)


def rate_of_cycles(cycles: float) -> float:
    return LANES_A_CLOCK * MHZ * 1e6 / cycles


def s_of(rate: float) -> float:
    return rate * REF_MHZ / MHZ / REF


# Measured: `rate_squaring sq`'s median at 4 waves. Modelled: cycles a warp-squaring.
GPU = {
    "FOLD 0, the red team's form (measured)": s_of(5.079e10),
    "FOLD 5, column-chained (measured best)": s_of(6.531e10),
    "column form at the probe's mix (713 cycles)": s_of(rate_of_cycles(713)),
    "Karatsuba at the probe's mix (640 cycles)": s_of(rate_of_cycles(640)),
    "column form, multiply pipe only (152 x 4.02)": s_of(rate_of_cycles(152 * 4.02)),
    "Karatsuba, multiply pipe only (124 x 4.02)": s_of(rate_of_cycles(124 * 4.02)),
}
# Squarings/s a physical core (`rate_squaring ifma`: G = 1, both threads of 24 cores), and the IFMA-only port
# bound (130 IFMA per 8 words on two ports at the host card's `clock.turbo`), over the host card's `cpu.sockets` ×
# `cpu.cores` cores; the node's VM shows fewer.
HOST = {"none": 0.0, f"IFMA measured, {HOST_CORES} cores": HOST_CORES * 2.84e8,
        f"IFMA-only bound, {HOST_CORES} cores": HOST_CORES * 8 * 2 * TURBO_HZ / 130}


def gamma(x: float, k: int) -> tuple[float, ...]:
    return tuple(MU + 100 * d / (k * x) for d in D)


def main() -> None:
    print(f"x₁ honest at FOLD 5: {X1 / GPU['FOLD 5, column-chained (measured best)']:.1f} (x₁ = {X1:.0f} at s = 1)")
    print("γ = μ_chip + μ_sample + d/(k·x₁,adv), d = 1.27 / 1.81, at k = 2 and k = 3; d* is where γ reaches 1% at k = 2")
    for gname, s in GPU.items():
        for hname, host in HOST.items():
            h = host / (GPUS * GPU_MAX)
            x = X1 / (s * (1 + h))
            g2, g3 = gamma(x, K), gamma(x, 3)
            d_star = (1 - MU) * K * x / 100
            print(f"  {gname:46} s {s:4.2f}  host {hname:26} h {100 * h:5.2f}%  x₁,adv {x:6.1f}  "
                  f"k2 γ {g2[0]:.2f}% / {g2[1]:.2f}%  d* {d_star:.2f}  k3 γ {g3[0]:.2f}% / {g3[1]:.2f}%")


if __name__ == "__main__":
    main()
