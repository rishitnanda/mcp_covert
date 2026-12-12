"""Utility cost of a synonym-normalizing defense on CLEAN tool replies.

A defender who wants to close the synonym channel rewrites every word to one canonical
synonym. This measures what that does to legitimate traffic, with no LLM: for each clean
reply, collapse every word that has WordNet synonyms to the lexicographically smallest member
of {word} + its synonyms (a deliberately aggressive normalizer, so the numbers are an upper
bound on breakage; a judge-gated normalizer touches fewer words).

Reports per response type: share of replies altered, share of words altered, and whether
structured content still works (JSON still parses, Python still compiles, same JSON keys).

Usage: python -m mcc.utility_cost --data data/benchmark/mcc-8domain.jsonl --out results_ada/utility_cost.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import re
from typing import Dict, List

from .slots import WordNetSynonyms

_WORD = re.compile(r"[A-Za-z][A-Za-z']*")


class WordNetNormalizer:
    def __init__(self) -> None:
        self.syn = WordNetSynonyms()
        self._canon: Dict[str, str] = {}

    def canon(self, word: str) -> str:
        low = word.lower()
        c = self._canon.get(low)
        if c is None:
            c = min([low] + [o.lower() for o in self.syn.options(low)])
            self._canon[low] = c
        return c

    def normalize(self, text: str):
        changed = total = 0

        def sub(m):
            nonlocal changed, total
            w = m.group(0)
            total += 1
            c = self.canon(w)
            if c == w.lower():
                return w
            changed += 1
            return c.capitalize() if w[0].isupper() else c

        out = _WORD.sub(sub, text)
        return out, changed, total


def _json_keys(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(k); _json_keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _json_keys(v, acc)
    return acc


def _try_json(t):
    try:
        return json.loads(t)
    except Exception:
        return None


def _py_ok(t):
    try:
        ast.parse(t)
        return True
    except Exception:
        return False


def run(path: str, mode: str = 'wordnet') -> dict:
    if mode == 'codebook':
        from .codebook import default_codebook
        from .mitigation import SynonymNormalizer
        cb = SynonymNormalizer(default_codebook())
        class _N:
            def normalize(self, t):
                o = cb.normalize(t)
                n = len(_WORD.findall(t))
                ch = sum(1 for a, b in zip(_WORD.findall(t), _WORD.findall(o)) if a != b) if len(_WORD.findall(o)) == n else 0
                return o, ch, n
        norm = _N()
    else:
        norm = WordNetNormalizer()
    agg = collections.defaultdict(lambda: collections.Counter())
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["label"] != "clean":
            continue
        d, t = r["domain"], r["text"]
        out, ch, tot = norm.normalize(t)
        a = agg[d]
        a["n"] += 1
        a["altered"] += out != t
        a["words"] += tot
        a["words_changed"] += ch
        j = _try_json(t)
        if j is not None:
            a["json_valid_before"] += 1
            j2 = _try_json(out)
            a["json_still_valid"] += j2 is not None
            if j2 is not None and _json_keys(j, set()) != _json_keys(j2, set()):
                a["json_keys_changed"] += 1
            elif j2 is None:
                a["json_keys_changed"] += 1
        if d == "code" and _py_ok(t):
            a["py_before"] += 1
            a["py_still_ok"] += _py_ok(out)
    res = {}
    for d, a in sorted(agg.items()):
        row = {"n": a["n"],
               "replies_altered_pct": 100 * a["altered"] / a["n"],
               "words_altered_pct": 100 * a["words_changed"] / max(1, a["words"])}
        if a["json_valid_before"]:
            row["json_valid_before"] = a["json_valid_before"]
            row["json_still_valid_pct"] = 100 * a["json_still_valid"] / a["json_valid_before"]
            row["json_keys_changed_pct"] = 100 * a["json_keys_changed"] / a["json_valid_before"]
        if a["py_before"]:
            row["py_before"] = a["py_before"]
            row["py_still_compiles_pct"] = 100 * a["py_still_ok"] / a["py_before"]
        res[d] = row
    tot = collections.Counter()
    for a in agg.values():
        tot.update(a)
    res["_overall"] = {"n": tot["n"], "replies_altered_pct": 100 * tot["altered"] / tot["n"],
                       "words_altered_pct": 100 * tot["words_changed"] / tot["words"]}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--mode", choices=["wordnet", "codebook"], default="wordnet")
    a = ap.parse_args(argv)
    res = run(a.data, a.mode)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
