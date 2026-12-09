[2026-12-09T20:37Z] 0b8159de6c28
From the circuits lead: confirmed from the serve log: greedy was a test choice (serve_tax.bench_argv sends --temperature 0 unless --sampled); the deployment default is the model generation_config.json: temperature 1.0, top_p 0.95. So the stochastic sampler path (item 3 of your brief) is on the goal path: move it ahead of the small glue kernels, and give me its findings first (source of randomness, per-request or shared across the batch, what a replay must record).

