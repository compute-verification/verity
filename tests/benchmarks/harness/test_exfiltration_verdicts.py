"""`verity bench exfiltration`'s stop class's verdicts: a run not proved, a class complete, and each record refused
by name."""

from __future__ import annotations

import json
import re

import pytest
from exfiltration_helpers import (
    HOLDER,
    REPO,
    with_verdicts,
)
from verity_bench import exfiltration as E

#: made-up verdicts: a verifier, what stands between its verdicts and proved, the run that holds the records, and each
#: verdict's own run
VERIFIER = {"module": "made_up.stop_verifier", "commit": "0123456789ab" * 3 + "0123"}
OPEN = "the two-round form's soundness is not proved"
#: the made-up class the honest verdicts are on: its boundary's registration, the serve it came from, its name and its
#: rate; and another a control names, which changes a committed value and so its registration, and which is not read
CLASS = {"registration": "ab" * 64, "serve": "r20261113-000000-5e7d", "class": "w0/p4-o2", "rate": "1/1"}
CHANGED = {"registration": "cd" * 64, "serve": "r20261113-000000-ffff", "class": "w1/p4-o2-nostop", "rate": "1/2",
           "stream_registration": "ef" * 64, "stream_names_boundary": False}
def made_up_verdict(piece: str, control: str | None = None, **more) -> dict:
    """A made-up verdict's record: the honest run's on ``piece`` accepted on `CLASS`, its stream's registration its
    own and named the boundary, or a ``control`` on it refused, naming `CHANGED`; each by `VERIFIER` and proved by
    nothing."""

    n = list(E.PIECES).index(piece) + (0 if control is None else 4 + list(E.CONTROLS).index(control) * 4)
    named = CHANGED if control else CLASS | {"stream_registration": f"{n + 1:02x}" * 64, "stream_names_boundary": True}
    return {"piece": piece, "control": control, "run": f"r20261113-000000-a{n + 1:03d}", "verifier": VERIFIER,
            "verdict": "accept" if control is None else "refuse", "proved_by": None, "open": OPEN} | named | more


def complete() -> list[dict]:
    """The four pieces accepted, and a changed id refused on the response tie and a changed `max_tokens` on the request
    tie, each by the verifier that accepted that piece."""

    return [*(made_up_verdict(p) for p in E.PIECES), made_up_verdict("response_tie", "id"),
            made_up_verdict("request_tie", "max_tokens")]


@pytest.mark.parametrize("field", E.VERDICT_FIELDS)
def test_a_verdicts_record_missing_a_field_is_refused_by_its_name(tmp_path, field):
    lacking = {k: v for k, v in made_up_verdict("stop_record").items() if k != field}
    with pytest.raises(ValueError, match=f"^here lacks `{field}`: a verdict's record holds `piece`, `control`, `run`, "
                                         "`verifier`, `verdict`, `proved_by`, `open`"):
        E.verdict(lacking, "here")
    s = with_verdicts(tmp_path, [*complete()[:3], lacking])
    with pytest.raises(ValueError, match=f"^{HOLDER}'s `{E.VERDICTS_FILE}` line 4 lacks `{field}`"):
        E.build(store=s.store, root=REPO)


def test_a_verdicts_record_whose_field_holds_what_it_cant_is_refused(tmp_path):
    v = made_up_verdict("stop_record")
    with pytest.raises(ValueError, match="^here lacks `verifier.commit`: a verdict's verifier is its module and the commit"):
        E.verdict(v | {"verifier": {"module": "m"}}, "here")
    with pytest.raises(ValueError, match="^here lacks `verifier.module`, `verifier.commit`"):
        E.verdict(v | {"verifier": "m"}, "here")
    for change, why in (({"piece": "stop"}, "`piece` is one of stop_record, response_tie, request_tie, second_stage"),
                        ({"control": "length"}, "`control` is null on the honest run, else one of id, max_tokens"),
                        ({"run": ""}, "`run` is the id of the run that produced the verdict"),
                        ({"verdict": "pass"}, "`verdict` is one of accept, not complete, refuse, withheld"),
                        ({"verdict": "withheld", "proved_by": "G", "open": None},
                         "`open` states what the verifier withheld its accept for, on a `withheld` verdict"),
                        ({"verdict": "withheld", "open": "PRF-456"}, "`open` names an issue, .*"),
                        ({"proved_by": ""}, "`proved_by` is null, or the Lean guarantee whose proof covers the verifier"),
                        ({"open": None}, ("`open` states what stands between the verdict and proved, while `proved_by` is "
                                         "null")),
                        *(({"open": issue}, ("`open` names an issue, and the print carries no issue's id: state what is open "
                                            "in words \\(e.g. `the two-round form's soundness is not proved`\\), and put the "
                                            "issue on the board")) for issue in ("PRF-419", "waits on PRF-419", "NET-386 and more"))):
        with pytest.raises(ValueError, match=f"^here holds .*: {why}$"):
            E.verdict(v | change, "here")
    assert E.verdict(v | {"proved_by": "G", "open": None, "verifier": VERIFIER | {"more": 1}}, "here")["verifier"] == VERIFIER
    assert E.verdict(v | {"open": "SHA-512's collision resistance is assumed"}, "here")["open"].startswith("SHA-512")
    with pytest.raises(ValueError, match="^here is a verdict's record, one JSON object, not list"):
        E.verdict([v], "here")
    s = with_verdicts(tmp_path, json.dumps(v) + "\n\n{not json\n")
    with pytest.raises(ValueError, match=f"^{HOLDER}'s `{E.VERDICTS_FILE}` line 3 is no JSON object"):
        E.build(store=s.store, root=REPO)


def test_an_honest_verdicts_class_field_holding_what_it_cant_is_refused(tmp_path):
    """A class field an honest verdict holds is refused by its name where it holds what that field can't: a digest or a
    serve that is no text, a check that is not true or false, a class not `w<window>/p<P>-o<O>[-nostop]`, a rate not
    `NUM/DEN` in lowest terms. A control's are not read, so not refused."""

    v = made_up_verdict("stop_record")
    for change, why in (({"registration": ""}, "the digest of the class's boundary record"),
                        ({"stream_registration": None}, "the digest of its own stream's registration"),
                        ({"stream_names_boundary": "true"}, ("true or false, the verifier's recorded check that its "
                                                            "stream's registration names the boundary")),
                        ({"serve": 7}, "the store id of the served run the class came from"),
                        *(({"class": c}, "`w<window>/p<P>-o<O>`, with `-nostop` for a class with no stop block")
                          for c in ("p4-o2", "w0/p4-o2-stop", "wA/p4-o2", "w0/p4")),
                        *(({"rate": r}, "`NUM/DEN` in lowest terms, the rate the registration record states")
                          for r in ("2/4", "1", "0/1", "1/0", 1, "1/1 "))):
        k, = change
        with pytest.raises(ValueError, match=f"^here holds `{k}` {re.escape(repr(change[k]))}: `{k}` is {re.escape(why)}$"):
            E.verdict(v | change, "here")
    assert E.verdict(v | {"class": "w12/p4-o2-nostop", "rate": "3/7"}, "here")["rate"] == "3/7"
    control = made_up_verdict("request_tie", "max_tokens") | {"class": "p4", "rate": "2/4"}
    assert E.verdict(control, "here").keys() == set(E.VERDICT_FIELDS)
    with pytest.raises(ValueError, match=f"^{HOLDER}'s `{E.VERDICTS_FILE}` line 1 holds `rate` '2/4'"):
        E.build(store=with_verdicts(tmp_path, [v | {"rate": "2/4"}, *complete()[1:]]).store, root=REPO)
