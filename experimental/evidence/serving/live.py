"""Clients of vLLM's HTTP server on a tiny Llama, and the runs they made: live.py FOLDER

vLLM's environment is as for `record.py`. When requests arrive depends on the clients, so no two recordings are the same.
`check.py` runs the program in Lean on every run.
"""
import http.client, json, sys, tempfile, threading, time
import record
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from verity_vllm.integration import VerityVLLM
from verity_vllm.mirror.serve import Room

SCENARIO = dict(budget=64, seqs=2, blocks=4, threshold=0, hidden=16, heads=2, positions=48, layers=3, prefix=True)
SHARED = [f"w{3 + i * 7 % 61}" for i in range(33)]  # more than one block of 32


def ask(address, path, leave=False, **body):
    """What the server says. `leave`: hang up after the first piece of a streamed answer."""
    c = http.client.HTTPConnection(address.removeprefix("http://"), timeout=60)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if leave:
        r.readline(), r.close(), c.close()
        return "left"
    return r.status, json.loads(r.read())


def main(folder):
    with tempfile.TemporaryDirectory() as d:
        arguments = {**record.arguments(SCENARIO, d), "skip_tokenizer_init": False}
        words = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2, **{f"w{i}": i for i in range(3, record.VOCAB)}}, "<unk>"))
        words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        PreTrainedTokenizerFast(tokenizer_object=words, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
                                chat_template="{% for m in messages %}{{ m.content }} {% endfor %}").save_pretrained(d)
        model = VerityVLLM(arguments, Room(requests=3, steps=24, random=True, stops=2))
        program, said = model.program, {}
        with model.listen() as server:
            def client(i):
                chat = dict(model=d, messages=[{"role": "user", "content": " ".join([*SHARED, f"w{10 + i}"])}], max_tokens=4 + i % 3)
                time.sleep(0.03 * i)
                if i == 1:  # goes away
                    said[i] = ask(server.address, "/v1/chat/completions", leave=True, **{**chat, "max_tokens": 9}, stream=True, temperature=0, ignore_eos=True)
                elif i == 3:  # greedy, by numbers, with a stop token
                    said[i] = ask(server.address, "/v1/completions", model=d, prompt=[5, 6, 7], temperature=0, max_tokens=8, stop_token_ids=[61])
                elif i == 5:  # ended by a stop string, which only the server knows of
                    said[i] = ask(server.address, "/v1/completions", model=d, prompt=[5, 6, 7], temperature=0, max_tokens=8, stop=["w40"])
                else:
                    said[i] = ask(server.address, "/v1/chat/completions", **chat, temperature=1.2)
            clients = [threading.Thread(target=client, args=(i,)) for i in range(6)]
            [c.start() for c in clients], [c.join() for c in clients]
            refused = ask(server.address, "/v1/completions", model=d, prompt=[5], max_tokens=2, temperature=0, presence_penalty=1.0)
        assert model.program is program
        assert refused[0] == 400 and "penalties" in refused[1]["error"]["message"], refused
        text = lambda a: a if a == "left" else (lambda c: c["text"] if "text" in c else c["message"]["content"])(a[1]["choices"][0])
        said = {i: text(a) for i, a in said.items()}
        # Every answer a client got is the text of a request's tokens.
        made = [" ".join(f"w{t}" for t in o if t > 2) for r in server.runs for o in r.outputs]
        assert all(a == "left" or any(m.startswith(a.strip()) for m in made) for a in said.values()), (said, made)
    assert any(e["kind"] == "leave" for r in server.runs for e in r.recorded["trace"])
    for r in server.runs:
        print([(e["request"], e["before_step"]) for e in r.recorded["trace"] if e["kind"] == "leave"], [[tuple(x) for x in s["rows"]] for s in r.steps], r.outputs, len(r.advice), "bits")
    json.dump({"scenario": "live", "runs": [r.recorded for r in server.runs]}, open(f"{folder}/live.json", "w"))
    open(f"{folder}/live.bin", "wb").write(program)
    model.stored.tofile(f"{folder}/live.weights")


if __name__ == "__main__":
    main(*sys.argv[1:])
