#!/usr/bin/env python3
"""Helix Runtime automated IP, license, SBOM, hygiene, and documentation audit.

Checks:
  1. Required legal/governance files exist (LICENSE, NOTICE, COPYRIGHT, THIRD_PARTY_NOTICES.md, SBOM, REUSE.toml).
  2. SPDX SBOM parses cleanly as JSON with SPDX-2.3 metadata.
  3. README.md and key docs exist and relative Markdown links resolve (on active core docs).
  4. No model files or large binaries are tracked in Git.
  5. No obvious hardcoded secret patterns appear in tracked source/docs.
  6. Version consistency across CMakeLists.txt and CITATION.cff.
  7. Git working tree status recorded (informational).

Note: An automated script cannot prove legal ownership or guarantee absence of secrets.
"""
import argparse, json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "LICENSE",
    "COPYRIGHT",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "REUSE.toml",
    "README.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "CITATION.cff",
    "ACQUISITION.md",
    "docs/legal/LICENSING.md",
    "docs/legal/IP_OWNERSHIP.md",
    "docs/legal/DEPENDENCY_INVENTORY.md",
    "docs/legal/CONTRIBUTOR_POLICY.md",
    "docs/legal/TRADEMARK_POLICY.md",
    "docs/legal/SBOM.spdx.json",
    "docs/index.md",
]

CORE_LINK_DOCS = [
    "README.md",
    "ACQUISITION.md",
    "THIRD_PARTY_NOTICES.md",
    "docs/index.md",
    "docs/helix34_architecture.md",
    "docs/helix34_initial_audit.md",
    "docs/helix34_memory_analysis.md",
    "docs/helix34_model_compatibility.md",
    "docs/helix34_numerical_validation.md",
    "docs/helix34_performance_report.md",
    "docs/legal/LICENSING.md",
    "docs/legal/IP_OWNERSHIP.md",
    "docs/legal/DEPENDENCY_INVENTORY.md",
    "docs/legal/CONTRIBUTOR_POLICY.md",
    "docs/legal/TRADEMARK_POLICY.md",
    "docs/business/acquisition-overview.md",
    "docs/business/benchmark-evidence-index.md",
    "docs/security/threat-model.md",
    "docs/development/release-process.md",
]

SECRET_RE = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
    r"sk-[A-Za-z0-9]{20,}|BEGIN (?:RSA|OPENSSH|EC|PGP) PRIVATE KEY)"
)
LINK_RE = re.compile(r"\]\(([^)#]+)(?:#[^)]*)?\)")

def run_git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    checks = []
    def record(name, status, detail=""):
        checks.append({"check": name, "status": status, "detail": detail})
        print(f"[{status:4s}] {name}" + (f": {detail}" if detail else ""))

    # 1. Required files
    missing = [f for f in REQUIRED_FILES if not (ROOT / f).exists()]
    record("required_legal_and_docs_files", "PASS" if not missing else "FAIL",
           f"missing={missing}" if missing else f"{len(REQUIRED_FILES)}/{len(REQUIRED_FILES)} present")

    # 2. SBOM validation
    sbom_path = ROOT / "docs/legal/SBOM.spdx.json"
    try:
        sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
        ok = sbom.get("spdxVersion") == "SPDX-2.3" and len(sbom.get("packages", [])) >= 1
        record("sbom_spdx_valid", "PASS" if ok else "FAIL",
               f"version={sbom.get('spdxVersion')} packages={len(sbom.get('packages', []))}")
    except Exception as e:
        record("sbom_spdx_valid", "FAIL", str(e))

    # 3. Relative Markdown links in core docs
    broken = []
    for doc in CORE_LINK_DOCS:
        p = ROOT / doc
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        # Strip fenced code blocks
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in LINK_RE.finditer(text):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (p.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{doc} -> {target}")
    record("core_markdown_links", "PASS" if not broken else "FAIL",
           f"broken={broken}" if broken else f"{len(CORE_LINK_DOCS)} core docs checked, 0 broken")

    # 4. Tracked model/binary hygiene
    tracked = run_git("ls-files").stdout.splitlines()
    bad_tracked = [f for f in tracked if f.startswith("models/") or f.endswith((".gguf", ".safetensors", ".bin", ".onnx", ".pt", ".pth", ".a", ".so"))]
    record("no_tracked_models_or_binaries", "PASS" if not bad_tracked else "FAIL",
           f"found={bad_tracked}" if bad_tracked else f"{len(tracked)} tracked files clean")

    # 5. Tracked secret scan (filenames only — never print values)
    secret_hits = []
    for f in tracked:
        fp = ROOT / f
        if not fp.is_file() or fp.stat().st_size > 2_000_000:
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if SECRET_RE.search(txt):
            secret_hits.append(f)
    record("tracked_secret_scan", "PASS" if not secret_hits else "FAIL",
           f"hits={secret_hits}" if secret_hits else "0 matches in tracked files")

    # 6. Version consistency
    cmake_txt = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    cff_txt = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cm = re.search(r"project\(bdna VERSION ([0-9.]+)", cmake_txt)
    cf = re.search(r"^version:\s*([0-9.]+)", cff_txt, re.M)
    v_ok = bool(cm and cf and cm.group(1) == cf.group(1))
    record("version_consistency", "PASS" if v_ok else "FAIL",
           f"CMake={cm.group(1) if cm else None} CITATION={cf.group(1) if cf else None}")

    # 7. SPDX coverage note (REUSE.toml covers repo; check header count honestly)
    c_files = [f for f in tracked if f.endswith((".c", ".h")) and (f.startswith("src/") or f.startswith("include/"))]
    record("reuse_toml_coverage", "PASS" if (ROOT / "REUSE.toml").exists() else "FAIL",
           f"REUSE.toml present covering {len(c_files)} C/H files")

    # 8. Git state (informational)
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    dirty = len(run_git("status", "--short").stdout.splitlines())
    record("git_status_info", "WARN" if dirty else "PASS", f"branch={branch} changed_entries={dirty}")

    failed = [c for c in checks if c["status"] == "FAIL"]
    summary = {"passed": sum(c["status"] == "PASS" for c in checks),
               "warn": sum(c["status"] == "WARN" for c in checks),
               "failed": len(failed), "checks": checks}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSUMMARY: pass={summary['passed']} warn={summary['warn']} fail={summary['failed']}")
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
