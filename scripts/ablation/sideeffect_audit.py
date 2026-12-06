#!/usr/bin/env python3
"""How many generated operations DROP a side effect their own spec states in prose?

    python3 scripts/ablation/sideeffect_audit.py                       # every skill in the store
    python3 scripts/ablation/sideeffect_audit.py tau2-retail --verbose
    python3 scripts/ablation/sideeffect_audit.py --self-check

THE DEFECT THIS COUNTS
`/cancel_pending_order`'s OpenAPI description says "the payment will be refunded ... added to the
user's gift card balance". Its response schema carries payment_history.transaction_type in
{payment, refund}. The generated skill's write section says "Leave all other Order fields
unchanged" and never mentions the refund. Two independent generations did this.

The pattern in retail: the two operations that DID get an append rule are the two whose mutation has
a schema footprint you can point at (exchange_price_difference, payment_method_id). Cancel's refund
exists only in prose. So the hypothesis is that the write section is derived from the SCHEMA and not
from the DESCRIPTION, with a conservative default filling the gap.

TWO DEFECT CLASSES, DELIBERATELY NOT MERGED
An earlier version of this script counted both as one number and got airline wrong: its mutation
verbs matched the words "Cancel"/"Update" in the operation's own name, flagging a generation bug
where there was none. The distinction matters because the two have different fixes.

  DROPPED   the spec states a consequence in prose and the skill's write section does not carry it.
            Retail's cancel_pending_order: "the payment will be refunded ... added to the user's
            gift card balance". The information was in the input and the generator lost it.
            -> fixable in the generator: have the write section consume the description.

  SILENT    the spec states no consequence at all ("Cancel the whole reservation."), yet the real
            implementation has one. Airline is entirely this. No generator can recover what its
            input never said.
            -> fixable only by enriching the spec, or by inducing the rule from the seed.

WHAT IS AND IS NOT CLAIMED
This is a CANDIDATE flag, not a verdict. It fires when the description asserts a mutation and the
write section neither names the mutated field nor states any addition — deliberately biased toward
false positives, because a missed side effect is silent and a false positive costs one read. Every
hit is printed with the sentence that triggered it so it can be judged by eye.
"""

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "skills"))
from store import (  # noqa: E402
    ABLATIONS_DIR,
    is_generation_dirname,
    skill_dir,
    store_root,
)

STORE = store_root()

#: Verbs that assert the operation CHANGES something, as opposed to describing what it returns.
MUTATION = re.compile(
    r"\b(refund(ed|s)?|append(ed|s)?|add(ed|s)?|credit(ed|s)?|increase[sd]?|decrease[sd]?|"
    r"deduct(ed|s)?|charge[sd]?|transferr?(ed|s)?|reduce[sd]?|updat(e|ed|es)|set to|"
    r"chang(e|ed|es)|remov(e|ed|es)|cancel(led|s)?)\b", re.I)
#: Operation names that mutate by definition, for specs too terse to say so.
WRITE_OPS = r"(cancel|update|modify|book|send|transfer|return|exchange|set|create|delete|add|remove)_"

#: A write section that says only "everything else stays the same" is the default that hides the bug.
BLANKET = re.compile(r"(Leave|Preserve)\s+(all\s+)?other[^\n]{0,80}unchanged", re.I)
#: Side-effect verbs that assert a CONSEQUENCE rather than naming the operation. Used only to rank
#: which sentence to show as evidence, never to decide whether an op is flagged.
STRONG = re.compile(r"\b(refund(ed|s)?|credit(ed|s)?|append(ed|s)?|add(ed|s)?|increase[sd]?|"
                    r"deduct(ed|s)?|balance|charge[sd]?|transferr?(ed|s)?)\b", re.I)

#: Phrases by which a write section actually admits to adding something.
ADDS = re.compile(r"\b(append|add|insert|extend|credit|increase|push)\b", re.I)


def sections(md: str) -> dict[str, str]:
    """op-name -> its SKILL.md section."""
    out = {}
    for m in re.finditer(r"###\s*/(\w+)[^\n]*\n(.*?)(?=\n###\s|\Z)", md, re.S):
        out[m.group(1)] = m.group(2)
    return out


def write_block(sec: str) -> str:
    """The Write / store-access part of a section — where a mutation must be stated to take effect."""
    m = re.search(r"\*\*(Store access|Write)\*\*(.*?)(?=\*\*(Success|Response|Errors|Failure)|\Z)", sec, re.S)
    if m:
        return m.group(2)
    m = re.search(r"\*\*Write\*\*(.*?)(?=\n\s*-\s\*\*|\Z)", sec, re.S)
    return m.group(1) if m else sec


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!])\s+", text or "") if s.strip()]


def audit(skill_dir: pathlib.Path, verbose: bool = False) -> dict:
    md_p, api_p = skill_dir / "SKILL.md", skill_dir / "api.json"
    if not (md_p.exists() and api_p.exists()):
        return {}
    secs = sections(md_p.read_text())
    api = json.loads(api_p.read_text())
    hits, silent, checked = [], [], 0
    for path, node in (api.get("paths") or {}).items():
        op = path.lstrip("/")
        sec = secs.get(op)
        if not sec:
            continue
        desc = " ".join((m.get("description") or m.get("summary") or "")
                        for m in node.values() if isinstance(m, dict))
        # A sentence only counts as a stated consequence if it asserts something BEYOND the
        # operation's own name — "Cancel the whole reservation." is not evidence of anything.
        claims = [t for t in sentences(desc) if STRONG.search(t)]
        claims.sort(key=lambda t: (-len(STRONG.findall(t)), len(t)))
        if not MUTATION.search(desc or "") and not re.match(WRITE_OPS, op):
            continue
        checked += 1
        wb = write_block(sec)
        silent_wb = not ADDS.search(wb) and bool(BLANKET.search(wb))
        if claims and silent_wb:
            hits.append({"op": op, "claims": claims[:2]})
        elif not claims:
            silent.append(op)
    if verbose:
        for h in hits:
            print(f"    DROPPED  {h['op']}")
            for c in h["claims"]:
                print(f"        spec states: {' '.join(c.split())[:140]}")
        for op in silent:
            print(f"    SILENT   {op}  (spec asserts no consequence; nothing to generate from)")
    return {"skill": skill_dir.name, "mutating_ops": checked, "dropped": len(hits),
            "silent": len(silent), "ops": [h["op"] for h in hits], "silent_ops": silent}


def _self_check() -> None:
    import tempfile
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "api.json").write_text(json.dumps({"paths": {
        "/drops_it": {"post": {"description": "The payment will be refunded to the user."}},
        "/states_it": {"post": {"description": "The payment will be refunded to the user."}},
        "/no_mutation": {"post": {"description": "Returns the order details."}},
    }}))
    (d / "SKILL.md").write_text(
        "### /drops_it POST\n- **Store access**\n  - **Write**\n    - set status\n"
        "    - Leave all other `Order` fields unchanged\n"
        "- **Success response**\n  - stuff\n"
        "### /states_it POST\n- **Store access**\n  - **Write**\n    - append a refund entry\n"
        "    - Leave all other `Order` fields unchanged\n"
        "- **Success response**\n  - stuff\n"
        "### /no_mutation POST\n- **Store access**\n  - **Read**\n    - read it\n")
    r = audit(d)
    assert r["ops"] == ["drops_it"], r
    assert r["silent_ops"] == [], r
    # The regression that motivated the split: a terse spec whose only mutation word IS the
    # operation name must land in SILENT, never in DROPPED.
    (d / "api.json").write_text(json.dumps({"paths": {
        "/cancel_reservation": {"post": {"description": "Cancel the whole reservation."}}}}))
    (d / "SKILL.md").write_text("### /cancel_reservation POST\n- **Store access**\n  - **Write**\n"
                                "    - set status\n    - Leave all other fields unchanged\n")
    r2 = audit(d)
    assert r2["dropped"] == 0 and r2["silent_ops"] == ["cancel_reservation"], r2
    print("self-check OK: dropped vs silent separated; a terse spec is not a generation bug")


def main(argv: list[str]) -> int:
    if "--self-check" in argv:
        _self_check()
        return 0
    verbose = "--verbose" in argv
    named = [a for a in argv[1:] if not a.startswith("-")]
    # Ablations are nested under the parent they were cut from, so a name is not a plain join and a
    # one-level scan would miss them. Auditing them matters: the blanket-preserve bug this looks for
    # is inherited from the parent by every variant that keeps the write section.
    if named:
        dirs = [skill_dir(n, STORE) for n in named]
    else:
        dirs = []
        for p in sorted(STORE.iterdir()):
            if not p.is_dir() or p.name.startswith("_") or p.name.startswith("."):
                continue
            # Skip `<name>_<stamp>` generation dirs: each ACTIVE one is already reached through its
            # `<name>` symlink (which is a dir, so it matches here), and the rest are historical.
            # Auditing those would report the same skill several times over — once per generation
            # ever produced — with no column saying which is live, so a stale finding reads as a
            # current one.
            if is_generation_dirname(p.name):
                continue
            dirs.append(p)
            abl = p / ABLATIONS_DIR
            if abl.is_dir():
                dirs.extend(sorted(a for a in abl.iterdir()
                                   if a.is_dir() and not a.name.startswith(".")))
    print(f"{'skill':30}{'mutating ops':>14}{'DROPPED':>9}{'SILENT':>8}")
    print("-" * 72)
    tot = [0, 0, 0]
    for d in dirs:
        r = audit(d, verbose)
        if not r:
            continue
        print(f"{r['skill']:30}{r['mutating_ops']:>14}{r['dropped']:>9}{r['silent']:>8}"
              + (f"   dropped: {', '.join(r['ops'])}" if r["ops"] and not verbose else ""))
        tot[0] += r["mutating_ops"]; tot[1] += r["dropped"]; tot[2] += r["silent"]
    print("-" * 72)
    print(f"{'TOTAL':30}{tot[0]:>14}{tot[1]:>9}{tot[2]:>8}"
          + (f"   DROPPED {tot[1] / tot[0]:.0%}, SILENT {tot[2] / tot[0]:.0%} of mutating ops"
             if tot[0] else ""))
    print("\nDROPPED = spec states a consequence, the write section carries none.")
    print("          The information was in the input and was lost -> fix the GENERATOR.")
    print("SILENT  = the spec states no consequence at all, yet the real implementation has one.")
    print("          No generator can recover this -> enrich the SPEC, or induce from the SEED.")
    print("Both biased toward false positives; read them with --verbose.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
