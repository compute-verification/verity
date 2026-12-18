from collections import Counter

from verity_vllm.program.frontend import dispatch as D
from verity_vllm.program.frontend.targets import row_statics


def test_dispatch_and_recognize_agree_on_every_row():
    assert not [k for k, n in Counter(r.key for r in D.ROWS).items() if n > 1]
    assert not [k for k, n in Counter((*r.key[:4], r.kernel) for r in D.ROWS if r.kernel).items() if n > 1]
    for r in D.ROWS:
        assert D.dispatch(r.arch, r.operation, r.format, r.mode, r.build) is r
        if r.kernel is not None:
            assert D.recognize(r.arch, r.kernel, r.operation, r.format, r.build) is r
        for name in r.variants + r.calls + ((r.rule,) if r.rule else ()):
            D.resolve(name)
        row_statics(r)

