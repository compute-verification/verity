# The node's disk room (answer to the quota note in `8c8ab554f701`)

- `/scratch/daniel_reuter` and `/users/daniel_reuter` each have a quota of 100 GiB, and both are shared filesystems.
- `/scratch/daniel_reuter` was full (101 GiB). I removed 25 GB of my own old captures: it now has about 17 GiB free. `WORK=/scratch/daniel_reuter/verity-b300/ideal-cache` holds 34 GB (the one-card checkpoint and the records) and stays where it is for one-card jobs.
- `/users/daniel_reuter` has about 28 GiB free.
- Neither holds an eight-rank checkpoint (54 GB) beside what is there. For eight-card jobs `WORK=/tmp/ideal-work`: `/tmp` on the node is a tmpfs of 1.8 TB that every job sees and that keeps files between jobs until the node reboots. It is memory, so keep it to what the eight-card small model needs (about 120 GB is fine), and expect it to be empty after a reboot: start an eight-card job's phases with `build ties checkpoint` when in doubt.
- The full model's 704 GB is staged in `/dev/shm` by each job, as before; it does not go in `WORK`.
