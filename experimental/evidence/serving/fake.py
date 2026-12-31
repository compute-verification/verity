"""A hand-written run in the step trace's schema, to test the tools before vLLM is available."""
import json, sys
def S(m):
    return {"max_tokens": m}
tr = [{"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 5, "sampling": S(3)},
      {"kind": "arrive", "request": "b", "before_step": 1, "prompt_len": 2, "sampling": S(4)}]
def st(k, rows, new, em, fin=None):
    if fin is None:
        fin = {}
    tr.append({"kind": "step", "step": k, "rows": rows, "new": new, "resumed": [], "emitted": em, "finished": fin})
st(0, [["a", 0, 4]], ["a"], {})
st(1, [["a", 4, 1], ["b", 0, 2]], ["b"], {"a": 1, "b": 1})
st(2, [["a", 5, 1], ["b", 2, 1]], [], {"a": 1, "b": 1}, {"b": {"reason": "stop"}})
st(3, [["a", 6, 1]], [], {"a": 1}, {"a": {"reason": "length"}})
json.dump({"trace": tr, "requests": 3, "positions": 16, "layers": 2, "budget": 4, "max_running": 2, "blocks": 8,
           "block_size": 4, "threshold": 0, "prompts": [[5, 6, 7, 8, 9], [3, 4]], "outputs": [[11, 12, 13], [14, 2]],
           "eos": 2}, open(sys.argv[1], "w"))
