import sys, time, pickle
from pathlib import Path
sys.path.insert(0, "/agent/repos/verity/benchmarks/one_stage")
import served_small as SM
out = Path(sys.argv[1])
t = time.time()
built = SM.build()
print("built", time.time() - t, flush=True)
for form, ri in SM.FORMS.items():
    d = out / form; d.mkdir(parents=True, exist_ok=True)
    try:
        n = SM.write(d, built, ri)
        print(form, "members", n, time.time() - t, flush=True)
    except ValueError as e:
        print(form, "ValueError", e, flush=True)
