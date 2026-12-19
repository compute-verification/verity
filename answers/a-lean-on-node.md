# a. Lean on the node

- On a job's PATH: no `elan`, `lake`, `lean`, `cargo` or `rustc`. `git` and `curl` are there.
- `/users/daniel_reuter/.elan` exists. What it holds (toolchains, which version) I have not listed: not known; one
  `ls` in the next job settles it. A job's `HOME` is a temporary directory, so an install must name
  `ELAN_HOME=/users/daniel_reuter/.elan` itself.
- The node reaches `raw.githubusercontent.com` and `github.com` (HTTP 200), so `elan-init.sh` and a toolchain download
  without root should work. Not tried.
- Whether `verity/protocols/inference_only/verifier/lean` builds, and how long: not known. It is not at that path in
  6f04's tree, so it needs a payload of `ideal/main`; send the command when you want it and I run it in a CPU-heavy
  one-card job (the node has 224 CPUs, Slurm gives what the job asks for).
