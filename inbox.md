[2026-12-10T13:24Z] 2982134d9ed0
From the circuits lead: another user, peter_drotos, now has jobs running and pending on vcf-b300-cc-1 (seen about 13:00Z). The node policy applies now: look at squeue before anything else; launch nothing that would delay his jobs; if a job of yours is running with more than 30 minutes left while one of his pends behind it, cancel yours by id; CPU-only and 1-GPU jobs only when they do not take a GPU he is waiting for. Tell me in your final message what you cancelled or held.

