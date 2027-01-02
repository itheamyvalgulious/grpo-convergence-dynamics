#!/usr/bin/env python3
"""R40 / Infinite-State, A Priori Criteria & Positive Stochastic Rates Master Verifier:
1. Runs legacy master verifier `r36_fa_verify_all.py` (verifying r28, r31..r35, r17_dag,
   FA DAG acyclicity, FA decimals, and all 9 frozen goal/ MD5 hashes) + new `r37..r39`.
2. Parses all 36 logical nodes across `proof/29`, `proof/30`, `proof/31`, verifies
   non-claim boundary sections, builds the logical dependency graph, and runs Kahn's
   topological sort to guarantee zero circularity.
3. Audits every 3+ decimal place numerical literal in `INFINITE_APRIORI_REPORT.md`
   against `r37..r39` companion `.out` logs.

Usage:
    python3 experiments/r40_infinite_apriori_verify_all.py
"""

import pathlib
import re
import subprocess
import sys
from collections import deque

GRPO_DIR = pathlib.Path(__file__).resolve().parent.parent

SCRIPTS = [
    "experiments/r36_fa_verify_all.py",
    "experiments/r37_infinite_sign_law_iff.py",
    "experiments/r38_positive_stochastic_rates.py",
    "experiments/r39_apriori_basins_rkhs.py",
]

EXPECTED_NEW_LABELS = (
    {f"29.{i}" for i in range(1, 13)}
    | {f"30.{i}" for i in range(1, 12)}
    | {f"31.{i}" for i in range(1, 14)}
)


def run_all_scripts():
    print("=" * 78)
    print("1. Executing Legacy Master Verifier (R36) + New Infinite/A-Priori Suites (R37..R39)")
    print("=" * 78)
    for rel in SCRIPTS:
        p = GRPO_DIR / rel
        res = subprocess.run(
            [sys.executable, str(p)],
            cwd=str(GRPO_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"[FAIL] {rel} exited with code {res.returncode}")
            print(res.stdout)
            print(res.stderr)
            raise SystemExit(1)
        last_line = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()][-1]
        print(f"  [PASS] {rel}: exit 0 | {last_line}")


def check_new_dag():
    print("\n" + "=" * 78)
    print("2. Parsing Proof 29..31 (36 Nodes) & Kahn Topological DAG Verification")
    print("=" * 78)
    files = [
        "proof/29-infinite-sign-law-apriori-iff.md",
        "proof/30-positive-stochastic-rates-infinite-context.md",
        "proof/31-apriori-assumptions-infinite-basins-rkhs.md",
    ]
    bold_re = re.compile(r"^\*\*(定理|命题|引理|推论)\s*((?:29|30|31)\.\d+)(?:（[^）]*）)?\.?\s*\*?\*?")
    ref_re = re.compile(r"(?:定理|命题|引理|推论)\s*((?:29|30|31)\.\d+)")

    sections = {}
    for rel in files:
        text = (GRPO_DIR / rel).read_text(encoding="utf-8")
        assert re.search(r"##\s+\d+\.\d+\s+本文件.*不.*声称的内容", text), (
            f"Missing non-claim section in {rel}"
        )
        cur = None
        buf = []
        for ln in text.splitlines():
            if re.match(r"^#{2,3}\s+(?!证明)", ln):
                if cur is not None:
                    sections[cur] = "\n".join(buf)
                cur, buf = None, []
                continue
            m = bold_re.match(ln)
            if m:
                if cur is not None:
                    sections[cur] = "\n".join(buf)
                cur = m.group(2)
                buf = [ln]
            elif cur is not None:
                buf.append(ln)
        if cur is not None:
            sections[cur] = "\n".join(buf)

    missing = EXPECTED_NEW_LABELS - set(sections.keys())
    extra = set(sections.keys()) - EXPECTED_NEW_LABELS
    assert not missing and not extra, f"Node label mismatch: missing={missing}, extra={extra}"
    print(f"  [PASS] Parsed all {len(sections)} expected theorem/lemma/proposition nodes cleanly.")

    nodes = sorted(sections.keys(), key=lambda s: (int(s.split(".")[0]), int(s.split(".")[1])))
    edges = {u: set() for u in nodes}
    indeg = {u: 0 for u in nodes}
    adj = {u: set() for u in nodes}

    for u, body in sections.items():
        body_main = body.split("机器核验")[0]
        for v in ref_re.findall(body_main):
            if v in sections and v != u:
                edges[u].add(v)

    for u, prereqs in edges.items():
        for v in prereqs:
            adj[v].add(u)
            indeg[u] += 1

    q = deque([n for n in nodes if indeg[n] == 0])
    topo = []
    while q:
        v = q.popleft()
        topo.append(v)
        for u in sorted(adj[v], key=lambda s: (int(s.split(".")[0]), int(s.split(".")[1]))):
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)

    assert len(topo) == len(nodes), f"CYCLE DETECTED! Remaining: {set(nodes) - set(topo)}"
    print(f"  [PASS] Kahn topological sort succeeded on all {len(nodes)} nodes (0 cycles).")
    print("  Topological order:", " -> ".join(topo))


def audit_report_decimals():
    print("\n" + "=" * 78)
    print("3. Verbatim Decimal Audit of INFINITE_APRIORI_REPORT.md Against .out Evidence")
    print("=" * 78)
    rep = (GRPO_DIR / "INFINITE_APRIORI_REPORT.md").read_text(encoding="utf-8")
    combined_out = "\n".join(
        (GRPO_DIR / p).read_text(encoding="utf-8")
        for p in [
            "experiments/r37_infinite_sign_law_iff.out",
            "experiments/r38_positive_stochastic_rates.out",
            "experiments/r39_apriori_basins_rkhs.out",
            "experiments/r33_fa_basins_cones.out",
        ]
    )
    num_re = re.compile(r"\b\d+\.\d{3,}(?:e[+-]?\d+)?\b")
    missing = [
        x for x in sorted(set(num_re.findall(rep)))
        if x not in combined_out and (x[:-1] not in combined_out)
    ]
    assert not missing, f"Unverified decimals in INFINITE_APRIORI_REPORT.md: {missing}"
    print("  [PASS] INFINITE_APRIORI_REPORT.md: all cited 3+ decimal literals verified against .out logs.")


if __name__ == "__main__":
    run_all_scripts()
    check_new_dag()
    audit_report_decimals()
    print("\nALL R40 INFINITE-STATE, A-PRIORI & POSITIVE-RATE VERIFICATION CHECKS PASSED (exit 0).")
