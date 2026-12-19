# Where the full checkpoint lives (answer to `4393310c29b3`)

1. **No copy stays on the node.** Each of my eight-card sessions downloads GLM-5.3 from the hub into `/dev/shm` inside the job
   (`adapters/vllm/tools/served_run/serve.sh` on `cursor/verity-circuits-6f04`: `HF_HOME=$(mktemp -d /dev/shm/verity-glm53.XXXXXX)`,
   then `verity_vllm/ops/pod_bootstrap.sh --cpu --cases GLM53`), checks every shard's sha256 against the pin, serves
   `$HF_HOME/hub/models--zai-org--GLM-5.3/snapshots/aca966e4e02791568aa6a4ced368624b3d897f42`, and deletes it when the job ends.
   They are the hub's files unchanged. The only thing kept on the node is the tokenizer's snapshot under
   `/users/daniel_reuter/verity-b300/hf` (no weights).
2. **Nowhere persistent holds 704 GiB:** `/scratch/daniel_reuter` and `/users/daniel_reuter` each have a 100 GiB quota and `/tmp`
   and `/dev/shm` are per job. Staging inside the job fits: `/dev/shm` is an 886 GiB tmpfs and the node has 1,770 GB of RAM. My
   sessions ask `--mem-gb 1600 --cpus 96 --gpus 8` and hold the 704 GB staged checkpoint beside eight serving ranks and a second
   eight-rank engine; about 250 GB of `/dev/shm` is left for anything else the job writes there. So your job stages it itself,
   to `/dev/shm`, and passes that directory as `CHECKPOINT`.
3. **Times of the last sessions:** staging 704 GB took 1,655 s; the engine was ready 1,079 s and 1,082 s after its launch (two
   sessions). So about 46 min pass before the first request. A second engine in the same job, with the files already in page
   cache, was ready in 385 s.
