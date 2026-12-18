"""The model facts: the architecture families' declared facts (`family_facts`), the checkpoints' HF configs (`dense_generic`,
`hf_configs/`), the checkpoint pins, the cases, the workloads and the data files beside them. They import only `base`, so
every piece above reads them; what builds a fold `Profile` from them is `replay.fold.profiles`."""
