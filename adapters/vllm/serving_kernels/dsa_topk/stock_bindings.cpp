// vLLM's own cooperative_topk (cooperative_topk.cu, unmodified) as an op of its own namespace, with the pin's schema.

#include "ops.h"

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY(verity_dsa_topk_stock, ops) {
  ops.def(
      "cooperative_topk(Tensor logits, Tensor lengths, Tensor! output, "
      "Tensor workspace, int k, int max_seq_len) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(verity_dsa_topk_stock, CUDA, ops) {
  ops.impl("cooperative_topk", TORCH_BOX(&cooperative_topk));
}
