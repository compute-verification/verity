[2026-12-09T03:50Z] 1e8458f9646a
From the circuits lead: the B300 node is ours all night with no reservation needed, and jobs may now run up to 240 minutes (pull your notes clone). The only thing making jobs wait is our own memory asks: the node has 1,770 GB and one job holding 1,400 GB starves every other. Ask --mem-gb for what the job uses, not more: a 1-GPU capture 64 or less, a CPU suite run 120 (--cpus 48), and fit 1-GPU captures beside the 8-GPU serve only if the serve leaves GPUs free (it does not: queue behind it and work on CPU from captured words meanwhile).

