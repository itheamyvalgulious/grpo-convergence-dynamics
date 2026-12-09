#!/usr/bin/env python3
"""R41 / Lean 4 Full-Repository Formalization Kernel & Axiom Verifier:
1. Executes `lake build` on `lean/` (`GRPO` library: all 8 modules), asserting exit code 0.
2. Scans all `.lean` source files in `lean/` to verify zero syntactic `sorry`, `admit`, or `axiom`
   declarations, and counts lines of code, definitions, lemmas, and theorems per module.
3. Queries the Lean 4 (`v4.35.0`) kernel directly via `#print axioms` on EVERY public `theorem`
   and `lemma` across all 8 modules, asserting that every theorem depends ONLY on Lean's
   standard classical axioms (`propext`, `Classical.choice`, `Quot.sound`) — ZERO `sorryAx`
   and ZERO custom/native-trust axioms.

Usage:
    python3 experiments/r41_lean_verify_all.py
"""

import os
import pathlib
import re
import subprocess
import sys

GRPO_DIR = pathlib.Path(__file__).resolve().parent.parent
LEAN_DIR = GRPO_DIR / "lean"

MODULES = [
    ("Prelude", "GRPO", LEAN_DIR / "GRPO" / "Prelude.lean"),
    ("SignLaw", "GRPO.SignLaw", LEAN_DIR / "GRPO" / "SignLaw.lean"),
    ("SafetyCone", "GRPO.SafetyCone", LEAN_DIR / "GRPO" / "SafetyCone.lean"),
    ("SampleBias", "GRPO.SampleBias", LEAN_DIR / "GRPO" / "SampleBias.lean"),
    ("BoundaryBasins", "GRPO.BoundaryBasins", LEAN_DIR / "GRPO" / "BoundaryBasins.lean"),
    ("StochasticRates", "GRPO.StochasticRates", LEAN_DIR / "GRPO" / "StochasticRates.lean"),
    ("StatisticalMinimax", "GRPO.StatisticalMinimax", LEAN_DIR / "GRPO" / "StatisticalMinimax.lean"),
    ("AprioriAssumptions", "GRPO.AprioriAssumptions", LEAN_DIR / "GRPO" / "AprioriAssumptions.lean"),
]

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def lean_env():
    env = os.environ.copy()
    elan_bin = str(pathlib.Path.home() / ".elan" / "bin")
    if elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def step1_lake_build():
    print("=" * 78)
    print("1. Running Full `lake build` on Lean 4 Formalization (`lean/`)")
    print("=" * 78)
    res = subprocess.run(
        ["lake", "build"],
        cwd=str(LEAN_DIR),
        env=lean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print("[FAIL] `lake build` failed!")
        print(res.stdout)
        print(res.stderr)
        raise SystemExit(1)
    print(res.stdout.strip())
    print("  [PASS] `lake build` succeeded with exit code 0.")


def step2_parse_and_syntactic_audit():
    print("\n" + "=" * 78)
    print("2. Source Audit & Public Theorem/Lemma Extraction Across All 8 Modules")
    print("=" * 78)
    thm_re = re.compile(r"^(?:protected\s+)?(theorem|lemma)\s+([A-Za-z0-9_']+)")
    def_re = re.compile(
        r"^(?:noncomputable\s+|protected\s+)*(def|abbrev|structure|inductive)\s+([A-Za-z0-9_']+)"
    )
    forbidden_decl_re = re.compile(r"^\s*axiom\s+", re.M)

    all_theorems = []
    total_lines = 0
    total_defs = 0

    for short_name, ns, path in MODULES:
        txt = path.read_text(encoding="utf-8")
        lines = txt.splitlines()
        total_lines += len(lines)
        assert not forbidden_decl_re.search(txt), f"Custom `axiom` declaration found in {path}!"

        no_block = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        no_comments = re.sub(r"--.*$", "", no_block, flags=re.M)
        bad_tokens = re.findall(r"\b(sorry|admit)\b", no_comments)
        assert not bad_tokens, f"Forbidden tactic token {bad_tokens} in {path}!"

        mod_thms = []
        mod_defs = 0
        ns_stack = []
        for raw_ln in lines:
            ln = raw_ln.strip()
            if ln.startswith("namespace "):
                sub = ln[len("namespace "):].strip()
                ns_stack.append(sub)
                continue
            if ln.startswith("end "):
                sub = ln[len("end "):].strip()
                if ns_stack and ns_stack[-1] == sub:
                    ns_stack.pop()
                continue
            if ln.startswith("private "):
                continue
            md = def_re.match(ln)
            if md:
                mod_defs += 1
                continue
            mt = thm_re.match(ln)
            if mt:
                full_ns = ".".join(ns_stack) if ns_stack else ns
                full_name = f"{full_ns}.{mt.group(2)}"
                mod_thms.append(full_name)

        total_defs += mod_defs
        all_theorems.extend(mod_thms)
        print(
            f"  [PASS] {short_name:20s}: {len(lines):5d} lines | "
            f"{mod_defs:3d} defs/structures | {len(mod_thms):3d} public theorems/lemmas | 0 sorry"
        )

    root_lines = len((LEAN_DIR / "GRPO.lean").read_text(encoding="utf-8").splitlines())
    total_lines += root_lines
    print("-" * 78)
    print(
        f"  TOTAL: {total_lines} lines | {total_defs} definitions/structures | "
        f"{len(all_theorems)} public theorems/lemmas"
    )
    return all_theorems


def step3_kernel_axiom_audit(all_theorems):
    print("\n" + "=" * 78)
    print(f"3. Lean 4 Kernel `#print axioms` Audit on All {len(all_theorems)} Theorems/Lemmas")
    print("=" * 78)
    audit_lines = ["module\n", "public import GRPO\n", "@[expose] public section\n"]
    for full_name in all_theorems:
        audit_lines.append(f"#print axioms {full_name}")
    audit_lines.append("\nend")
    audit_src = "\n".join(audit_lines) + "\n"

    audit_file = LEAN_DIR / "GRPO" / "_TmpAxiomAudit.lean"
    try:
        audit_file.write_text(audit_src, encoding="utf-8")
        res = subprocess.run(
            ["lake", "env", "lean", str(audit_file)],
            cwd=str(LEAN_DIR),
            env=lean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print("[FAIL] Kernel axiom audit script failed to typecheck!")
            print(res.stdout[-4000:])
            print(res.stderr[-4000:])
            raise SystemExit(1)
    finally:
        if audit_file.exists():
            audit_file.unlink()

    # Parse all `'...' depends on axioms: [...]` or `'...' does not depend on any axioms` entries
    entry_re = re.compile(
        r"'(\S+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|(does not depend on any axioms))",
        re.S,
    )
    entries = entry_re.findall(res.stdout)
    assert len(entries) == len(all_theorems), (
        f"Expected {len(all_theorems)} axiom report entries, got {len(entries)}.\n"
        f"Sample output:\n{res.stdout[:1000]}"
    )

    used_axioms_union = set()
    pure_constructive_count = 0
    reported_names = set()

    for thm_name, ax_str, no_ax_flag in entries:
        reported_names.add(thm_name)
        if no_ax_flag:
            pure_constructive_count += 1
            continue
        axs = {a.strip() for a in ax_str.split(",") if a.strip()}
        disallowed = axs - ALLOWED_AXIOMS
        assert not disallowed, f"DISALLOWED AXIOM(S) {disallowed} in theorem {thm_name}!"
        used_axioms_union |= axs

    missing = set(all_theorems) - reported_names
    assert not missing, f"Theorems missing from kernel axiom audit: {missing}"

    print(f"  [PASS] Audited {len(entries)}/{len(all_theorems)} public theorems/lemmas in Lean 4 kernel.")
    print(f"  [PASS] Pure axiom-free constructive theorems : {pure_constructive_count}")
    print(f"  [PASS] Classical foundation axioms observed  : {sorted(used_axioms_union)}")
    print("  [PASS] Zero `sorryAx`, zero `ofReduceBool`, zero custom axioms.")


if __name__ == "__main__":
    step1_lake_build()
    thms = step2_parse_and_syntactic_audit()
    step3_kernel_axiom_audit(thms)
    print("\nALL R41 LEAN 4 KERNEL & AXIOM VERIFICATION CHECKS PASSED (exit 0).")
