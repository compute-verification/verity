# infra/vcf

What runs jobs on VCF's Slurm cluster (`login.verifiable.studio`) for the team: the launcher `research run --on vcf-*`
uses, and the control pod's workers for the staging Control. Only the control pod holds the cluster key and the
machine's Control token. A client never sends a shell line, an environment or a credential: it queues a job in Control,
and a worker claims it.

## The launcher

`payload.sh`, `vcf-job-run.sh`, `vcf-bench.sh`, `vcf-publish.sh`: one Slurm batch job from a commit's archive, its output
copied back to the pod and published with run custody. `vcf-bench.sh` runs `uv sync` and the commit's code as the cluster
account, so it is for the team's own commits.

## The workers

Each is one stdlib Python file on the pod, in a directory of its own, and runs nothing unless an enabling file beside it
holds the sha256 of the reviewed file. Each claims with `POST /api/jobs/claim {"recipe": NAME}`, takes one lease at a
time, launches it once, renews while it runs and finishes on the same lease. A job at a second attempt or of another
machine kind is finished `error`; a payload outside its recipe is finished `failed`; neither is launched. Anything the
worker can't account for (a claim answered neither 200 nor 204, a launch with no receipt, a finish never answered)
writes `STOPPED` and ends it until a person clears it.

| File | Recipe | Where | Payload beside `repo`, `recipe`, `key`, `commit` |
| --- | --- | --- | --- |
| `glm_worker.py` | `glm53-serving-v1` | B300, in the reservation | `gpus` 1 or 8, `minutes` 15 to 240, `workloads`, `phases` |
| `repo_worker.py` | `repo-run-v1` | B300, in the reservation | `gpus` 1 to 8, `cpus` 1 to 16, `memoryGiB` 4 to 128, `minutes` 1 to 240, `argv` |
| `vcf_shared_worker.py` | `vcf-shared-v1` | one free GPU of `h100-sxm-1` or `a100-1`, no reservation | as `repo-run-v1`, at most 1 GPU, 4 CPUs, 32 GiB, 30 minutes |
| `vcf_amd_worker.py` | `vcf-amd-v1` | one MI355X of `mi355-1`, in the AMD reservation; up to eight slots | as `repo-run-v1`, 1 GPU, at most 8 CPUs, 64 GiB, 120 minutes |

`repo` is `compute-verification/verity` and `commit` a full id of a public commit. `argv` is 1 to 64 strings, each 1 to
1,024 bytes with no control character; it is run as it is, never by a shell.

### What a worker checks before a claim

- The B300 workers: the time is inside a window of `config.json` whose agreed lines the operator's `STATUS.md` still
  holds; the reservation is active; the node is idle; the account has no job in the queue on any node, but for the other
  workers' jobs in the AMD partition and the shared worker's running jobs on its own two nodes (any other job holds the
  claim); the pod's disk
  has room. A job whose minutes, pending time and margin pass the window's end is finished `failed`.
- The AMD worker, in each slot: the reservation is active on the node to the end of the job's box, and the node has a
  free GPU and the job's CPUs and memory.
- The shared worker: a node of its two is up, has no `cc` feature, has the free GPU, CPUs and memory, and no reservation
  on it starts before the job's box ends. While a staged B300 worker is a file that reads the account's whole queue, it
  submits only while a job of the account is running on the B300 node with more time left than this job's box, and
  nothing else of the account is queued.

### What a `repo-run-v1`, `vcf-shared-v1` or `vcf-amd-v1` job runs in

The batch script is `repo_run_box.py` with the request written into it; nothing of the commit runs on the pod.

- It runs nothing unless Slurm gave the job a hard memory limit at or under the memory asked, no more CPUs than asked,
  and exactly the asked number of GPU devices; and nothing on a node without Landlock ABI 6 or off x86-64.
- The job has no network: the only socket it can make is a Unix stream or sequenced one, and none can connect, bind
  or listen, so a socket reaches nothing but its pair. It reads the system's directories and the node's Python environment
  (`verity-b300/venv312`, with torch), reads and writes its own directory under the job's `/tmp` (which counts as the
  job's memory) and `$OUT`, and uses its GPUs. It can't read the account's home or scratch, signal another process, or
  read one's memory. So a job can't install a package or download data.
- An AMD job's Python is the ROCm build of torch with numpy, and `$REPO_RUN_DATA` names a read-only directory holding
  enwik8's first 90,000,000 bytes as `train.txt` and the next 5,000,000 as `validation.txt`; the rest is not on the
  cluster.
- A process that connects to a Unix socket by name fails, as Python's multiprocessing does to pass a file descriptor;
  a torch `DataLoader` needs `num_workers=0`.
- The caller gets back, through Control's finish: the exit code, the seconds, the limits Slurm gave, the last 3,000
  characters of the log, and for each regular file under `$OUT` its path, size and sha256. The files themselves stay on
  the pod.

Each of the two has a mode that submits one fixed job and no other (`canary`, `probe`): a one-card torch gradient step,
run outside the commit's tree with `PYTHONSAFEPATH`, after one line of the log that says what the driver's `cuInit`
answered under each part of the box, with and without `/dev/shm`, in processes that run nothing of the commit.

## Try it

~~~text
uv run --no-sync pytest tests/infra/vcf/test_repo_run.py tests/infra/vcf/test_vcf_shared_worker.py tests/infra/vcf/test_glm_worker.py
python3 /data/platform-pilot-01/<worker>/<file>.py readiness     # on the pod: each gate and why it does not hold
~~~
