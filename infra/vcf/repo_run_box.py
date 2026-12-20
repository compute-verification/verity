#!/usr/bin/env python3
"""The Slurm job of a repo-run-v1 request: runs a public commit's argv with no network, inside a Landlock domain and
under a seccomp filter, or runs nothing.

repo_worker.py fills REQUEST_B64 and submits this file as the batch script; the request also names the GPU's maker, the
Python environment and any read-only data, which the worker fixes and no client does. It runs as the cluster account, which has
no container runtime and no user namespaces, so two kernel mechanisms are the isolation, and a node that lacks either
(Landlock under ABI 6, or not x86-64) runs nothing. The supervisor (this process) makes a directory on the node's own
disk and runs three children, each confined before it touches a byte of the commit:

  fetch    this file's code alone: downloads the commit's archive into the directory. TCP to 443; writes there only.
  job      unpacks the archive and execs the argv, with no shell and nothing interpolated, in an environment made here.
           Files: reads and executes the system's directories and the request's environment (a Python with torch),
           reads its data; reads and writes its directory, its own /dev/shm and the GPU devices; nothing else, so not the account's home, its
           scratch or another job's files. Network: none; no TCP (Landlock), and by seccomp no socket but a Unix
           stream or sequenced one, and no connect, bind or listen on any: so not the scheduler, another job's server,
           UDP or a path-named socket, while a library that makes a Unix socket and fails to connect it goes on. No
           signal to, and no ptrace or /proc read of, a process outside the domain; no io_uring, mount, namespace, bpf,
           perf or keyring call.
  collect  this file's code alone: lists the regular files under $OUT and copies those within the caps. Reads $OUT and
           writes result/ only.

Before any child, the supervisor checks what Slurm gave the job and runs nothing unless it holds: a hard memory limit
in its cgroup no larger than asked, no more CPUs in its affinity than asked, and exactly the asked number of GPU devices
that open. A canary request also runs outside the commit's tree with PYTHONSAFEPATH set, so it imports nothing of the
commit's. What leaves is result/: the capped log, a receipt
and the copied files. Not bounded by a quota: how much of the node's disk the job fills between two readings of its size.
"""
from __future__ import annotations

import base64
import ctypes
import glob
import gzip  # noqa: F401  (tarfile loads it late, which a confined process may not)
import hashlib
import json
import os
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

REQUEST_B64 = ""

ABI_MIN = 6
LOG_CAP, TAIL_CAP = 1 << 20, 1 << 16
COPY_CAP, COPY_FILES, LISTED = 256 << 20, 64, 512
DISK_CAP = 400 << 30
ARCHIVE_CAP = 8 << 30
SPARE_S = 90
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
ENVIRONMENT = ("/users/daniel_reuter/verity-b300/venv312", "/users/daniel_reuter/verity-b300/python")
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc", "/opt", "/proc", "/sys", "/run/systemd/resolve")
DEVICES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty")
GPU_ENV = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "SLURM_JOB_GPUS", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
# What differs by the GPU's maker: the device files a job opens, the variable that names its GPUs, and the files it may reach.
GPUS = {"nvidia": ("/dev/nvidia[0-9]*", "CUDA_VISIBLE_DEVICES", ("/dev/nvidia*", "/dev/nvidia-caps/*")),
        "amd": ("/dev/dri/renderD*", "ROCR_VISIBLE_DEVICES", ("/dev/kfd", "/dev/dri"))}


_libc = ctypes.CDLL(None, use_errno=True)
_CREATE, _ADD, _RESTRICT = 444, 445, 446
X, W_FILE, R_FILE, R_DIR, TRUNCATE, IOCTL = 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 14, 1 << 15
FS_ALL = (1 << 16) - 1
FS_FILE = X | W_FILE | R_FILE | TRUNCATE | IOCTL
READ = X | R_FILE | R_DIR
BIND, CONNECT = 1, 2
# x86-64 numbers: bind, listen; ptrace, process_vm_readv/writev, pidfd_getfd, process_madvise; io_uring_setup/enter/register;
# mount, umount2, open_tree, move_mount, fsopen, fsmount, mount_setattr, open_by_handle_at; unshare, setns; bpf,
# perf_event_open, userfaultfd; add_key, request_key, keyctl; kexec_load
DENIED = (49, 50, 101, 310, 311, 438, 440, 425, 426, 427, 165, 166, 428, 429, 430, 432, 442, 304, 272, 308, 321, 298, 323, 248, 249, 250, 246)
SOCKET, CONNECT_CALL = 41, 42
EPERM, EAFNOSUPPORT, ECONNREFUSED = 1, 97, 111


class _Ruleset(ctypes.Structure):
    _fields_ = (("fs", ctypes.c_uint64), ("net", ctypes.c_uint64), ("scoped", ctypes.c_uint64))


class _Path(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = (("access", ctypes.c_uint64), ("fd", ctypes.c_int32))


class _Port(ctypes.Structure):
    _fields_ = (("access", ctypes.c_uint64), ("port", ctypes.c_uint64))


def _sys(*args) -> int:
    r = _libc.syscall(*args)
    if r < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return r


def abi() -> int:
    """Landlock's version on this kernel, 0 where it has none."""
    try:
        return _sys(_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    except OSError:
        return 0


def confine(read: list[str], write: list[str], devices: list[str], ports: dict[int, int]) -> None:
    """Put this process, for good, in a domain that reaches only these; raises where any part of it was not made. A path of
    ``read`` or ``devices`` that does not exist is left out; one of ``write`` must exist."""
    if abi() < ABI_MIN:
        raise OSError("this kernel's Landlock is absent or older than the version that scopes signals")
    attr = _Ruleset(FS_ALL, BIND | CONNECT, 3)
    rules = _sys(_CREATE, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0))

    def allow(path: str, access: int, must: bool) -> None:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            if must:
                raise
            return
        try:
            if not os.path.isdir(path):
                access &= FS_FILE
            elif access & R_FILE:
                access |= R_DIR
            _sys(_ADD, rules, 1, ctypes.byref(_Path(access, fd)), ctypes.c_uint32(0))
        finally:
            os.close(fd)

    for p in read:
        allow(p, READ, False)
    for p in devices:
        allow(p, R_FILE | W_FILE | IOCTL, False)
    for p in write:
        allow(p, FS_ALL, True)
    for port, access in ports.items():
        _sys(_ADD, rules, 2, ctypes.byref(_Port(access, port)), ctypes.c_uint32(0))
    if _libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError("no_new_privs was not set")
    _sys(_RESTRICT, rules, ctypes.c_uint32(0))
    os.close(rules)


def deny_calls() -> None:
    """A seccomp filter for this process and its descendants, for good. socket() makes only a Unix stream or sequenced
    socket (any other answers EAFNOSUPPORT, as a host without that family would); connect() answers ECONNREFUSED, so a
    library that looks for a local daemon finds none; DENIED and every x32 call answer EPERM; a call of another
    architecture kills. Without connect, bind or listen a Unix socket reaches nothing but its pair. Raises where the
    filter was not installed."""
    if os.uname().machine != "x86_64":
        raise OSError("the call filter is written for x86-64 alone")
    ret, allow = lambda errno: (0x06, 0, 0, 0x00050000 | errno), (0x06, 0, 0, 0x7FFF0000)
    ins = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0), (0x35, 0, 1, 0x40000000), ret(EPERM)]
    family = [(0x20, 0, 0, 16), (0x15, 1, 0, socket.AF_UNIX), ret(EAFNOSUPPORT),
              (0x20, 0, 0, 24), (0x54, 0, 0, 0xF), (0x15, 2, 0, socket.SOCK_STREAM), (0x15, 1, 0, socket.SOCK_SEQPACKET), ret(EAFNOSUPPORT), allow]
    ins += [(0x15, 0, len(family), SOCKET), *family, (0x20, 0, 0, 0), (0x15, 0, 1, CONNECT_CALL), ret(ECONNREFUSED)]
    for nr in DENIED:
        ins += [(0x15, 0, 1, nr), ret(EPERM)]
    ins.append(allow)
    raw = b"".join(struct.pack("HBBI", *i) for i in ins)
    buf = ctypes.create_string_buffer(raw)

    class _Prog(ctypes.Structure):
        _fields_ = (("len", ctypes.c_ushort), ("filter", ctypes.c_void_p))

    prog = _Prog(len(ins), ctypes.addressof(buf))
    if _libc.prctl(38, 1, 0, 0, 0) != 0 or _libc.prctl(22, 2, ctypes.byref(prog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "the call filter was not installed")


def _memory_max() -> int | None:
    """The smallest hard memory limit on this process's cgroup or one above it, None where there is none (cgroup v2 alone)."""
    with open("/proc/self/cgroup") as f:
        rows = [ln.strip().split(":", 2) for ln in f]
    path = next((r[2] for r in rows if len(r) == 3 and r[0] == "0" and r[1] == ""), None)
    if path is None:
        return None
    found, d = [], os.path.normpath("/sys/fs/cgroup/" + path)
    while d.startswith("/sys/fs/cgroup") and d != "/sys/fs/cgroup":
        try:
            with open(d + "/memory.max") as f:
                v = f.read().strip()
            if v.isdigit():
                found.append(int(v))
        except OSError:
            pass
        d = os.path.dirname(d)
    return min(found) if found else None


def _gpus_open(pattern: str = GPUS["nvidia"][0]) -> int:
    n = 0
    for dev in glob.glob(pattern):
        try:
            os.close(os.open(dev, os.O_RDWR))
            n += 1
        except OSError:
            pass
    return n


def limits_refusal(request: dict, memory_max=_memory_max, cpus=lambda: len(os.sched_getaffinity(0)), gpus_open=None,
                   env=os.environ) -> tuple[dict, str | None]:
    """What Slurm gave this job, and why that is not the request's limits (None where it is): nothing runs otherwise."""
    pattern, named, _ = GPUS[request.get("gpu", "nvidia")]
    try:
        seen = {"memory_max": memory_max(), "cpus": cpus(), "gpus_open": gpus_open() if gpus_open else _gpus_open(pattern),
                "gpus_named": len([x for x in env.get(named, "").split(",") if x])}
    except (OSError, ValueError) as e:
        return {}, f"the job's limits were not read: {e}"
    if seen["memory_max"] is None or seen["memory_max"] > request["memoryGiB"] << 30:
        return seen, "no hard memory limit of the cgroup at or under the memory asked"
    if not 1 <= seen["cpus"] <= request["cpus"] + request["cpus"] % 2:
        return seen, "more CPUs are allowed than were asked"
    if seen["gpus_open"] != request["gpus"] or seen["gpus_named"] != request["gpus"]:
        return seen, "the GPU devices that open are not exactly the number asked"
    return seen, None


def fetch_github(commit: str, dst: str) -> None:
    url = "https://codeload.github.com/compute-verification/verity/tar.gz/" + commit
    with urllib.request.urlopen(url, timeout=120) as res, open(dst, "wb") as f:
        n = 0
        while chunk := res.read(1 << 20):
            n += len(chunk)
            if n > ARCHIVE_CAP:
                raise OSError("the commit's archive is over its cap")
            f.write(chunk)


def unpack(archive: str, commit: str, tree: str) -> None:
    """The archive's files under ``tree``, its one top directory dropped; refused unless it says it is ``commit``'s."""
    with tarfile.open(archive) as tf:
        if tf.pax_headers.get("comment") != commit:
            raise OSError("the archive does not name the commit")
        for m in tf:
            parts = m.name.split("/")[1:]
            if not parts or m.name.startswith("/") or ".." in parts or not (m.isreg() or m.isdir() or m.issym()):
                continue
            m.name = "/".join(parts)
            if hasattr(tarfile, "tar_filter"):
                tf.extract(m, tree, filter="tar")
            else:
                tf.extract(m, tree)


def places(request: dict) -> tuple[list[str], list[str]]:
    """The Python environment the job reads and runs, and the data it only reads."""
    return list(request.get("environment") or ENVIRONMENT), list(request.get("data") or [])


def environment(work: str, request: dict) -> dict[str, str]:
    """What the job's processes see: paths inside its directory, its GPUs, and nothing of the account's."""
    env, data = places(request)
    e = {"PATH": f"{env[0]}/bin:{work}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": f"{work}/home",
         "TMPDIR": f"{work}/tmp", "OUT": f"{work}/out", "XDG_CACHE_HOME": f"{work}/cache", "XDG_DATA_HOME": f"{work}/data",
         "XDG_CONFIG_HOME": f"{work}/config", "UV_CACHE_DIR": f"{work}/uv-cache", "UV_PYTHON_INSTALL_DIR": f"{work}/python",
         "UV_TOOL_DIR": f"{work}/tools", "LANG": "C.UTF-8", "REPO_RUN_COMMIT": request["commit"], "UV_OFFLINE": "1",
         "PIP_NO_INDEX": "1", "HF_HUB_OFFLINE": "1", "VIRTUAL_ENV": env[0], "OMP_NUM_THREADS": str(request["cpus"])}
    if data:
        e["REPO_RUN_DATA"] = data[0]
    e.update({k: os.environ[k] for k in GPU_ENV if k in os.environ})
    return e


def fetch(request: dict, work: str) -> None:
    """Confined to TCP 443 and to writing ``work``: the commit's archive at work/source.tar.gz."""
    confine(list(SYSTEM), [work], [], {443: CONNECT})
    fetch_github(request["commit"], f"{work}/source.tar.gz")


def _gpu_init(request: dict, devices: list[str]) -> dict:
    """How each of the job's device files opens, and what the GPU's own runtime answers: NVIDIA's cuInit by its driver
    library (0 is success), or for AMD the provisioned torch's count of devices, in a process that runs nothing else."""
    opened = {}
    for dev in devices:
        if os.path.isdir(dev):
            continue
        try:
            os.close(os.open(dev, os.O_RDWR | os.O_CLOEXEC))
            opened[dev[5:]] = "ok"
        except OSError as e:
            opened[dev[5:]] = os.strerror(e.errno)
    if request.get("gpu", "nvidia") == "nvidia":
        try:
            return {"devices": opened, "cuInit": ctypes.CDLL("libcuda.so.1").cuInit(0)}
        except OSError as e:
            return {"devices": opened, "cuInit": f"not loaded: {e}"[:120]}
    env = environment(os.getcwd(), request)
    try:
        r = subprocess.run([f"{places(request)[0][0]}/bin/python", "-c", "import torch; print(torch.cuda.device_count())"], env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300, check=False)
        return {"devices": opened, "torch_devices": r.stdout.strip()[-40:] or f"exit {r.returncode}: {r.stderr.strip()[-160:]}"}
    except (OSError, subprocess.SubprocessError) as e:
        return {"devices": opened, "torch_devices": f"not run: {e}"[:160]}


def gpu_report(request: dict, work: str, read: list[str], devices: list[str], shm: list[str]) -> dict:
    """What the GPU's runtime answers in a process of its own under each part of the box, run before the job's child
    confines itself and before anything of the job's source is read: nothing but this file, the system's driver library
    and the provisioned environment runs in them. `box` is the job's own confinement; the others take one part away or
    grant /dev/shm, to say which part a failure belongs to."""
    variants = {"unconfined": (None, False), "landlock": ([work, *shm], False), "landlock+shm": ([work, "/dev/shm"], False),
                "calls": (None, True), "box": ([work, *shm], True), "box+shm": ([work, "/dev/shm"], True)}
    report: dict = {"shm_entries": len(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else None, "shm_granted": bool(shm)}
    for name, (write, calls) in variants.items():
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            try:
                if write is not None:
                    confine(read, write, devices, {})
                if calls:
                    deny_calls()
                out = _gpu_init(request, devices)
            except OSError as e:
                out = {"not confined": str(e)[:120]}
            os.write(w, json.dumps(out).encode())
            os._exit(0)
        os.close(w)
        with os.fdopen(r, "rb") as f:
            raw = f.read(1 << 16)
        os.waitpid(pid, 0)
        try:
            report[name] = json.loads(raw)
        except ValueError:
            report[name] = "no answer"
    return report


def child(request: dict, work: str) -> None:
    """Confine this process, then unpack the commit and become its argv. Exits 97 unconfined, 96 with no source, 95 with no
    such program; nothing of the commit is read before the domain and the filter hold."""
    try:
        for d in ("home", "tmp", "out", "bin", "tree"):
            os.makedirs(f"{work}/{d}", exist_ok=True)
        os.chdir(work)
        # Slurm's private /dev/shm is empty when the job starts; one that holds files is the node's, shared with other jobs.
        shm = ["/dev/shm"] if os.path.isdir("/dev/shm") and not os.listdir("/dev/shm") else []
        devices = [*DEVICES, *(d for pattern in GPUS[request.get("gpu", "nvidia")][2] for d in glob.glob(pattern))]
        read = [*SYSTEM, *(p for group in places(request) for p in group)]
        if request.get("canary"):
            print("repo-run: " + json.dumps(gpu_report(request, work, read, devices, shm), sort_keys=True), flush=True)
        confine(read, [work, *shm], devices, {})
        deny_calls()
    except OSError as e:
        print(f"repo-run: not confined, so nothing is run: {e}", flush=True)
        os._exit(97)
    env = environment(work, request)
    os.environ.clear()
    os.environ.update(env)
    try:
        unpack(f"{work}/source.tar.gz", request["commit"], f"{work}/tree")
        os.unlink(f"{work}/source.tar.gz")
    except (OSError, tarfile.TarError, ValueError) as e:
        print(f"repo-run: the commit's source was not had: {e}", flush=True)
        os._exit(96)
    if request.get("canary"):
        env.update(PYTHONSAFEPATH="1", PYTHONNOUSERSITE="1")
    os.chdir(f"{work}/tmp" if request.get("canary") else f"{work}/tree")
    sys.stdout.flush()
    try:
        os.execvpe(request["argv"][0], request["argv"], env)
    except OSError as e:
        print(f"repo-run: {request['argv'][0]!r} was not run: {e}", flush=True)
        os._exit(95)


def collect(out: str, result: str) -> None:
    """Confined to reading ``out`` and writing ``result``: list $OUT's regular files by path, size and sha256, and copy those
    within the caps. A link, a special file or a name outside NAME is counted and neither followed nor copied."""
    os.makedirs(f"{result}/artifacts", exist_ok=True)
    confine([*SYSTEM, out], [result], [], {})
    files, skipped, copied = [], 0, 0
    for top, dirs, names in os.walk(out, followlinks=False):
        dirs[:] = sorted(d for d in dirs if NAME.fullmatch(d) and not os.path.islink(f"{top}/{d}"))
        for name in sorted(names):
            rel = os.path.relpath(f"{top}/{name}", out)
            if not NAME.fullmatch(name) or rel.count("/") > 3 or len(files) >= LISTED:
                skipped += 1
                continue
            try:
                fd = os.open(f"{top}/{name}", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                skipped += 1
                continue
            with os.fdopen(fd, "rb") as f:
                st = os.fstat(fd)
                if not (st.st_mode & 0o170000) == 0o100000:
                    skipped += 1
                    continue
                keep = len([x for x in files if x["copied"]]) < COPY_FILES and copied + st.st_size <= COPY_CAP
                h, n = hashlib.sha256(), 0
                dst = None
                if keep:
                    os.makedirs(os.path.dirname(f"{result}/artifacts/{rel}"), exist_ok=True)
                    dst = open(f"{result}/artifacts/{rel}", "wb")
                while chunk := f.read(1 << 20):
                    n += len(chunk)
                    h.update(chunk)
                    if dst and copied + n <= COPY_CAP:
                        dst.write(chunk)
                if dst:
                    dst.close()
                    if copied + n > COPY_CAP:
                        os.unlink(dst.name)
                        keep = False
                copied += n if keep else 0
                files.append({"path": rel, "bytes": n, "sha256": h.hexdigest(), "copied": keep})
    with open(f"{result}/artifacts.json", "w") as f:
        json.dump({"files": files, "skipped": skipped, "copied_bytes": copied}, f)


def used(path: str) -> int:
    n = 0
    for top, _dirs, names in os.walk(path):
        for name in names:
            try:
                n += os.lstat(f"{top}/{name}").st_blocks * 512
            except OSError:
                pass
    return n


def supervise(request: dict, work: str, result: str, spawn, limit_s: float, collector=None, fetcher=None,
              disk_cap: int = DISK_CAP, every: float = 60, verify=limits_refusal) -> dict:
    """Run the child to its end, its limit or the disk's cap, with its output in result/log.txt (the first LOG_CAP bytes)
    and result/log-tail.txt (the last TAIL_CAP); then the receipt, written to result/receipt.json and returned."""
    os.makedirs(result, exist_ok=True)
    t0 = time.monotonic()
    seen, refused = verify(request)
    if refused is not None:
        receipt = {"commit": request["commit"], "exit": None, "signal": None, "stopped": None, "refused": refused, "limits": seen,
                   "seconds": 0, "landlock_abi": abi(), "log_bytes": 0, "log_truncated": False, "artifacts": None,
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME")}
        with open(f"{result}/receipt.json", "w") as f:
            json.dump(receipt, f)
        return receipt
    try:
        (fetcher or fetch_in_child)(request, work)
    except (OSError, subprocess.SubprocessError):
        pass  # the job's child says so: it finds no archive and exits 96
    p = spawn(request, work)
    why, tail, logged, looked, ended = None, b"", 0, t0, None
    with open(f"{result}/log.txt", "wb") as log:
        while True:
            ready, _, _ = select.select([p.stdout], [], [], 1.0)
            chunk = os.read(p.stdout.fileno(), 1 << 16) if ready else None
            if chunk == b"":
                break
            if chunk:
                if logged < LOG_CAP:
                    log.write(chunk[:LOG_CAP - logged])
                logged += len(chunk)
                tail = (tail + chunk)[-TAIL_CAP:]
            now = time.monotonic()
            if why is None and now - t0 > limit_s:
                why = "over its minutes"
            if why is None and now - looked > every:
                looked = now
                if used(work) > disk_cap:
                    why = "over the disk cap"
            if p.poll() is None:
                if why is not None:
                    os.killpg(p.pid, signal.SIGKILL)
            elif ended is None:
                ended = now
            elif now - ended > 5:  # a process that left the group still holds the pipe
                break
    rc = p.wait()
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    with open(f"{result}/log-tail.txt", "wb") as f:
        f.write(tail)
    artifacts = None
    try:
        (collector or collect_in_child)(f"{work}/out", result)
        with open(f"{result}/artifacts.json") as f:
            artifacts = json.load(f)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    receipt = {"commit": request["commit"], "exit": rc if rc >= 0 else None, "signal": -rc if rc < 0 else None,
               "stopped": why, "refused": None, "limits": seen, "seconds": round(time.monotonic() - t0), "landlock_abi": abi(), "log_bytes": logged,
               "log_truncated": logged > LOG_CAP, "artifacts": artifacts, "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "node": os.environ.get("SLURMD_NODENAME")}
    with open(f"{result}/receipt.json", "w") as f:
        json.dump(receipt, f)
    return receipt


def fetch_in_child(request: dict, work: str) -> None:
    subprocess.run([sys.executable, os.path.abspath(__file__), "--fetch", work], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900, check=True,
                   env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})


def collect_in_child(out: str, result: str) -> None:
    subprocess.run([sys.executable, os.path.abspath(__file__), "--collect", out, result], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800, check=True,
                   env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})


def spawn_self(request: dict, work: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", work], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--collect"]:
        collect(argv[1], argv[2])
        return 0
    request = json.loads(base64.b64decode(REQUEST_B64))
    if argv[:1] == ["--child"]:
        child(request, argv[1])
        return 98
    if argv[:1] == ["--fetch"]:
        fetch(request, argv[1])
        return 0
    result = os.path.join(os.environ["SLURM_SUBMIT_DIR"], "result")
    work = tempfile.mkdtemp(prefix="repo-run-", dir=os.environ.get("TMPDIR") or "/tmp")
    try:
        receipt = supervise(request, work, result, spawn_self, request["minutes"] * 60 - SPARE_S)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({k: receipt[k] for k in ("exit", "signal", "stopped", "refused", "limits", "seconds", "landlock_abi")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
