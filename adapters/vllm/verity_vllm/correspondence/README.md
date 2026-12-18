# verity_vllm.correspondence

A derived Program says what is computed. The correspondence says where each of its Calls happens when vLLM runs the
model: the module that owns it, its graph node, and its row. The query reads it to decide which values a Commit must
commit.

The record itself, `runtime-correspondence/v1`, is the PyTorch adapter's (`verity_torch.correspondence.runtime`),
which the translator writes into the Program it derives. This package holds its reader, `reader_for_query`, whose docstring
says what it reads.
