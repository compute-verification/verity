"""SPOT's cryptographic part of the remote composite's soundness error (`GUARANTEE`), in exact rationals."""
from __future__ import annotations

import functools
import json
import math
import re
import tomllib
from fractions import Fraction

from verity.protocol import MONITORING_PERIODS

from .figure import ROOT, Figure, Param, Scope, scopes

GUARANTEE = "Verity.Sampled.remote_soundness_deployedReady"
CONFIGURATION = ROOT / "tools" / "verity" / "configurations" / "remote.toml"
HASH_CARD = ROOT / "tools" / "verity" / "figures" / "commitment.all.json"
FLOCK = "verity/protocols/proof/flock/verifier/Flock"
S = "security/Proofs/Properties/Verity/Sampled.lean"
INSTANCE = "security/Proofs/Properties/Verity/Sampled/Instance.lean"
GAME = "security/Properties/Verity/Game.lean"
RATE = "security/Proofs/Flock/Soundness/Discharge/ZkBind/Rate.lean"
TABLE = "security/Proofs/Flock/Claims/NumbersTable.lean"
COMPOSER = "verity/commitments/periods/interface.py"
#: the scope and span k is chosen at, where the total is least
HEADLINE = ("world", "month")
SQRT_BITS = 64
#: e from below, so that every term dividing by it is bounded above
E_LOW = Fraction(2718281, 10 ** 6)
SHA512_BLOCK = 128
STATED = "stated: the verifier's code fixes it, the tree holds no count of it"


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _find(rel: str, pattern: str) -> re.Match[str]:
    if (m := re.search(pattern, _text(rel), re.M)) is None:
        raise SystemExit(f"{rel}: nothing matches {pattern!r}: its source changed, so update what figures/spot.py reads")
    return m


def _block(rel: str, start: str) -> str:
    """The declaration starting with ``start`` in ``rel``, to its first blank line."""
    text = _text(rel)
    if (i := text.find(start)) < 0:
        raise SystemExit(f"{rel}: no {start!r}: its source changed, so update what figures/spot.py reads")
    return text[i:text.find("\n\n", i)]


def _nat(expr: str) -> int:
    """A Lean natural literal: ``192`` or ``2 ^ 23``."""
    a, _, b = expr.partition("^")
    return int(a) ** int(b) if b else int(a)


def schedule() -> dict[str, int]:
    """The deployed `--zk` schedule, read from the Lean verifier: the largest m `Flock.Zk.queries0` accepts and its largest
    q₀, fast100's most levels and largest k₀ there, level 0's log length, the inner proof's padding and rate, and the
    coin tree's rounds."""
    q0 = _block(f"{FLOCK}/Zk.lean", "def queries0")
    m_max = max(int(x) for x in re.findall(r"m ≤ (\d+) then pure", q0))
    queries = max(int(x) for x in re.findall(r"pure \(?(?:if wide then )?(\d+)", q0) + re.findall(r"else (\d+)\)", q0))
    sched = f"{FLOCK}/Schedule.lean"
    rule = _find(sched, r"let levels := (.+)$").group(1)
    steps = [(int(a), int(b)) for a, b in re.findall(r"m ≤ (\d+) then (\d+)", rule)]
    last = int(re.search(r"else (\d+)$", rule).group(1))
    levels = max(next((v for top, v in steps if m <= top), last) for m in range(22, m_max + 1))
    k0 = max(int(x) for x in re.findall(r"(?:then|else) (\d+)", _find(sched, r"let k0 := (.+)$").group(1)))
    return {"m_max": m_max, "queries": queries, "levels": levels, "k0": k0,
            "log_len": int(_find(RATE, r"theorem zkLogLen\w+ : \w+ (\d+)").group(1)),
            "k_pad": int(_find(f"{FLOCK}/Zk.lean", r"^def K_PAD : Nat := (\d+)").group(1)),
            "inner_log_inv_rate": int(_find(f"{FLOCK}/Zk.lean", r"^def INNER_LOG_INV_RATE : Nat := (\d+)").group(1)),
            "rounds_log": int(re.search(r", (\d+), \d+⟩", _block(f"{FLOCK}/Zk.lean", "def coinSpec")).group(1))}


def slot_log() -> int:
    """The hm96 slot's log size in bits, as the composer defines it."""
    return int(_find(COMPOSER, r"^K_MAX, K_MIN, SLOT_LOG, \w+, \w+, \w+ = \d+, \d+, (\d+),").group(1))


def inner_n(m: int, k_log: int, k0: int, k_pad: int, inner_log_inv_rate: int) -> int:
    """`innerN` at `Flock.Zk.PadLayout.new m kLog k0`: nextPow2(len + K_PAD)·2^INNER_LOG_INV_RATE, with
    len = 204 + 2(m − 6) + 2(kLog − 6) + 4k₀."""
    length = 204 + 2 * (m - 6) + 2 * (k_log - 6) + 4 * k0
    return 1 << (length + k_pad - 1).bit_length() << inner_log_inv_rate


def card_rate() -> Fraction:
    """The commitment card's measured SHA-512 compressions a second on one GPU."""
    return Fraction(json.loads(HASH_CARD.read_text())["value"]["hash_rate"]) / SHA512_BLOCK


def base_params() -> dict[str, Param]:
    """Every parameter the terms read but k and ρ."""
    s = schedule()
    law = tomllib.loads(CONFIGURATION.read_text())["service"]["law"]
    if not re.fullmatch(r"rate:\d+/\d+(?::\d+)?", law):
        raise SystemExit(f"{CONFIGURATION}: sampling design {law!r} is no rate design, which figures/spot.py reads")
    n_max = max(inner_n(m, m, k0, s["k_pad"], s["inner_log_inv_rate"]) for m in range(25, s["m_max"] + 1)
                for k0 in range(s["k0"] + 1))
    hash_rate = Fraction(2 ** 33)
    if card_rate() > hash_rate:
        raise SystemExit(f"{HASH_CARD}: the measured rate {float(card_rate()):.3g} compressions a second exceeds the "
                         f"adversary's stated {hash_rate}: raise hash_rate in figures/spot.py")
    lines = _nat(_find(GAME, r"^def maxTreeLines : ℕ := (.+)$").group(1))
    coins = _nat(_find(GAME, r"^def maxTreeCoins : ℕ := (.+)$").group(1))
    return {
        "positions": Param(Fraction(2 ** (s["m_max"] - slot_log())), "upper bound: hm96 slots of one --zk table of "
                           f"2^m_max bits ({FLOCK}/Zk.lean, {COMPOSER}); the sample under {law} reads fewer"),
        "N": Param(Fraction(n_max), f"innerN, its largest at m ≤ {s['m_max']} ({FLOCK}/Zk.lean)"),
        "levels": Param(Fraction(s["levels"]), f"fast100's most levels ({FLOCK}/Schedule.lean)"),
        "log_len": Param(Fraction(s["log_len"]), f"level 0's log length ({RATE})"),
        "queries": Param(Fraction(s["queries"]), f"Flock.Zk.queries0's largest q₀ ({FLOCK}/Zk.lean)"),
        "rounds": Param(Fraction(2 * 2 ** s["rounds_log"] + 1), f"Live.rounds, 2·2^roundsLog + 1 ({FLOCK}/Zk.lean)"),
        "max_leaves": Param(Fraction(lines * coins), f"Verity.maxLeaves ({GAME})"),
        "calls_mul": Param(Fraction(int(_find(INSTANCE, r"def callsMulOf[\s\S]*?\| \.sampled => (\d+)").group(1))),
                           f"callsMulOf .sampled ({INSTANCE})"),
        "v": Param(Fraction(2 ** 40), "SHA-512 calls of one opening's verification, " + STATED),
        "w": Param(Fraction(2 ** 40), "SHA-512 calls of one acceptance check, " + STATED),
        "h": Param(Fraction(2 ** 40), "SHA-512 calls hashing one message, " + STATED),
        "roots_calls": Param(Fraction(2 ** 40), "SHA-512 calls recomputing the registration's roots, " + STATED),
        "M": Param(Fraction(2 ** 256), "free: the link finder's extraction trials; the bound falls as it grows"),
        "Rw": Param(Fraction(2 ** 256), "free: the link finder's rewinding trials; the bound falls as it grows"),
        "table_bound": Param(Fraction(1, 2 ** int(_find(TABLE, r"theorem εtable_zk[\s\S]*?\(-\((\d+) : ℝ\)\)").group(1))),
                             f"Claims.Flock.Numbers.εtable_zk ({TABLE}), where the table meets TabZK.M1"),
        "forge_rate": Param(Fraction(1, 2 ** 256), "euf-cma/lms-sha512-n64 at ε_forge(q) = q/2^256"),
        "hash_rate": Param(hash_rate, f"assumed: the adversary's compressions a second a GPU, at least {HASH_CARD.name}'s"),
    }


def with_k(p: dict[str, Param], k: int) -> dict[str, Param]:
    """``p`` at extraction budget k and the least ρ the rate condition 2^logLen₀/(e·k) ≤ ρ admits there."""
    rho = Fraction(2 ** int(p["log_len"].value)) / (E_LOW * k)
    return {**p, "k": Param(Fraction(k), "free: the extraction budget, where the world's month is least"),
            "rho": Param(rho, "free: the least rate margin k admits")}


def sqrt_up(x: Fraction) -> Fraction:
    """A rational at least √x, within 2^-SQRT_BITS of it relatively."""
    n, d = x.numerator, x.denominator
    return Fraction(math.isqrt(n * d * 4 ** SQRT_BITS) + 1, d * 2 ** SQRT_BITS)


def terms(p: dict[str, Param]) -> dict[str, tuple[Fraction, Fraction, Fraction]]:
    """Each term of `Verity.Sampled.Live.delta` that cryptography bounds, and SPOT's forgery term, as (a, b, c) of a play's
    a + b·t + c·t² at t calls, each irrational bounded upward. PoUW's and the policy's errors are open and the sampling
    term is not cryptography's: none is here."""
    v = {k: x.value for k, x in p.items()}
    sq, q513, q256, zero = sqrt_up(Fraction(1, 2 ** 513)), Fraction(1, 2 ** 513), Fraction(1, 2 ** 256), Fraction(0)
    rate = 1 / (1 - v["rho"])
    s = 2 * v["levels"] * sqrt_up(2 ** v["log_len"] * v["queries"]) + 2 * v["N"] + 2 + sqrt_up(v["k"])
    bind = v["positions"] / (1 - v["rho"])
    two = (v["rounds"] + 2) * sq * 2
    return {
        "table_iop": (rate * v["table_bound"], zero, zero),
        "table_collisions": (zero, rate * 2 * s * sq, rate * q513),
        "table_collisions_v": (rate * (2 * s * sq * v["v"] + v["v"] ** 2 * q513), rate * 2 * v["v"] * q513, zero),
        "binding": (bind * (1 / (E_LOW * v["M"]) + v["k"] / (E_LOW * v["Rw"])), bind * 2 * (1 + v["k"]) * q256, zero),
        "binding_w": (bind * 2 * v["w"] * (1 + v["k"]) * q256, zero, zero),
        "roots": (v["roots_calls"] * q256, zero, zero),
        "two_continuation": (zero, two, zero),
        "two_continuation_h": (two * v["h"], zero, zero),
        "hiding": (2 * v["max_leaves"] / 2 ** 257, zero, zero),
        "file_finders": (8 * q513, zero, zero),
        "read_finder": (zero, v["calls_mul"] * q256, zero),
        "forgery": (zero, v["calls_mul"] * v["forge_rate"], zero),
    }


def span(p: dict[str, Param], scope: Scope, seconds: int) -> tuple[int, int]:
    """The scope's plays and SHA-512 calls over ``seconds``."""
    return scope.machines * seconds // scope.window_s, int(scope.gpus * p["hash_rate"].value * seconds)


def total(p: dict[str, Param], scope: Scope, seconds: int) -> Fraction:
    """The terms pooled over the plays: at most plays·a + b·T + c·T², T the scope's calls (Σ t² ≤ T²)."""
    plays, calls = span(p, scope, seconds)
    return sum((plays * a + b * calls + c * calls * calls for a, b, c in terms(p).values()), Fraction(0))


def log2(x: Fraction) -> float:
    return math.log2(x.numerator) - math.log2(x.denominator)


@functools.cache
def params() -> dict[str, Param]:
    """`base_params` at the k, on a grid of 1/64 of a bit, where the headline's total is least."""
    p = base_params()
    scope = {s.name: s for s in scopes()}[HEADLINE[0]]
    secs = dict(MONITORING_PERIODS)[HEADLINE[1]]
    low = 2 ** int(p["log_len"].value) / E_LOW
    ks = sorted({int(2 ** (j / 64)) for j in range(16 * 64, 32 * 64)})
    return with_k(p, min((k for k in ks if k > low), key=lambda k: total(with_k(p, k), scope, secs)))


def _error(p: dict[str, Param], scope: Scope, seconds: int) -> float:
    return log2(total(p, scope, seconds))


def _share(p: dict[str, Param], scope: Scope, seconds: int) -> float:
    return log2(total(p, scope, seconds) / span(p, scope, seconds)[0])


ERROR = Figure("spot-crypto-error", "log2 of probability", GUARANTEE, params, _error)
SHARE = Figure("spot-crypto-error-share", "log2 of probability a machine-window", GUARANTEE, params, _share)
