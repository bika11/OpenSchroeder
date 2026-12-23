#!/usr/bin/env python3
"""Deterministic harness & documentation health checker for Audio Tuner.

Checks (stdlib only):
1. AGENTS.md exists and line count <= 150 (warn > 120).
2. Multi-agent symlinks (CLAUDE.md, .claude/skills, .cursor/skills) resolve cleanly.
3. Every .agents/rules/*.md <= 60 lines with YAML frontmatter containing description:.
4. Every .agents/skills/*/SKILL.md <= 300 lines with YAML frontmatter matching folder name and description:.
5. LEARNINGS.md <= 30 active entries (### L-... under ## Active Learnings).
6. Relative markdown links in AGENTS.md, README.md, .agents/rules/*.md, and .agents/skills/*/SKILL.md exist.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

ERRORS: list[str] = []
WARNINGS: list[str] = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[WARN] {msg}")


def fail(msg: str) -> None:
    ERRORS.append(msg)
    print(f"[FAIL] {msg}")


def count_lines(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    return len(text.splitlines())


def parse_frontmatter(text: str) -> dict[str, str] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end == -1:
        return None
    block = text[4:end]
    fields: dict[str, str] = {}
    current_key: str | None = None
    for line in block.splitlines():
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if m:
            current_key = m.group(1)
            fields[current_key] = m.group(2).strip()
        elif current_key and (line.startswith(" ") or line.startswith("\t")):
            fields[current_key] = (fields[current_key] + " " + line.strip()).strip()
    return fields


def strip_code(text: str) -> str:
    # Remove fenced code blocks and inline code spans before scanning markdown links.
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]*`", "", text)
    return text


def check_agents_md() -> None:
    agents = ROOT / "AGENTS.md"
    if not agents.is_file():
        fail("AGENTS.md is missing")
        return
    n = count_lines(agents)
    if n > 150:
        fail(f"AGENTS.md has {n} lines (hard limit: 150)")
    elif n > 120:
        warn(f"AGENTS.md has {n} lines (target: <= 120)")
    else:
        ok(f"AGENTS.md line budget ({n}/120 target, 150 hard limit)")


def check_symlinks() -> None:
    expected = [
        (ROOT / "CLAUDE.md", ROOT / "AGENTS.md"),
        (ROOT / ".claude" / "skills", ROOT / ".agents" / "skills"),
        (ROOT / ".cursor" / "skills", ROOT / ".agents" / "skills"),
    ]
    for link, target in expected:
        rel_link = link.relative_to(ROOT)
        if not link.is_symlink():
            fail(f"Symlink missing or not a symlink: {rel_link}")
            continue
        resolved = link.resolve()
        if not resolved.exists():
            fail(f"Broken symlink: {rel_link} -> {link.readlink()}")
        elif resolved != target.resolve():
            fail(f"Symlink target mismatch: {rel_link} -> {resolved} (expected {target.resolve()})")
        else:
            ok(f"Symlink {rel_link} -> {link.readlink()}")


def check_rules() -> None:
    rules_dir = ROOT / ".agents" / "rules"
    if not rules_dir.is_dir():
        fail(".agents/rules/ directory is missing")
        return
    rule_files = sorted(rules_dir.glob("*.md"))
    if not rule_files:
        warn("No rule files found in .agents/rules/")
        return
    for rf in rule_files:
        rel = rf.relative_to(ROOT)
        text = rf.read_text(encoding="utf-8")
        n = len(text.splitlines())
        if n > 60:
            fail(f"{rel} has {n} lines (limit: 60)")
        else:
            ok(f"{rel} line budget ({n}/60)")
        fm = parse_frontmatter(text)
        if not fm or not fm.get("description"):
            fail(f"{rel} missing YAML frontmatter 'description:'")
        else:
            ok(f"{rel} frontmatter valid")


def check_skills() -> None:
    skills_dir = ROOT / ".agents" / "skills"
    if not skills_dir.is_dir():
        fail(".agents/skills/ directory is missing")
        return
    skill_files = sorted(skills_dir.glob("*/SKILL.md"))
    if not skill_files:
        warn("No SKILL.md files found in .agents/skills/")
        return
    for sf in skill_files:
        rel = sf.relative_to(ROOT)
        folder_name = sf.parent.name
        text = sf.read_text(encoding="utf-8")
        n = len(text.splitlines())
        if n > 300:
            fail(f"{rel} has {n} lines (limit: 300)")
        else:
            ok(f"{rel} line budget ({n}/300)")
        fm = parse_frontmatter(text)
        if not fm:
            fail(f"{rel} missing YAML frontmatter")
            continue
        if fm.get("name") != folder_name:
            fail(f"{rel} frontmatter name={fm.get('name')!r} does not match folder {folder_name!r}")
        elif not fm.get("description"):
            fail(f"{rel} missing YAML frontmatter 'description:'")
        else:
            ok(f"{rel} frontmatter valid (name={folder_name})")


def check_learnings() -> None:
    learnings = ROOT / "LEARNINGS.md"
    if not learnings.is_file():
        fail("LEARNINGS.md is missing")
        return
    text = learnings.read_text(encoding="utf-8")
    m = re.search(r"^##\s+Active Learnings\s*$", text, flags=re.MULTILINE)
    if not m:
        fail("LEARNINGS.md missing '## Active Learnings' section")
        return
    section = text[m.end() :]
    next_h2 = re.search(r"^##\s+", section, flags=re.MULTILINE)
    if next_h2:
        section = section[: next_h2.start()]
    section = strip_code(section)
    entries = re.findall(r"^###\s+L-", section, flags=re.MULTILINE)
    count = len(entries)
    if count > 30:
        fail(f"LEARNINGS.md has {count} active entries (limit: 30 — prune/promote now)")
    else:
        ok(f"LEARNINGS.md active entries ({count}/30)")


def check_links() -> None:
    files: list[Path] = []
    for name in ("AGENTS.md", "README.md"):
        p = ROOT / name
        if p.is_file():
            files.append(p)
    rules_dir = ROOT / ".agents" / "rules"
    if rules_dir.is_dir():
        files.extend(sorted(rules_dir.glob("*.md")))
    skills_dir = ROOT / ".agents" / "skills"
    if skills_dir.is_dir():
        files.extend(sorted(skills_dir.glob("*/SKILL.md")))

    link_re = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
    broken = 0
    checked = 0
    for f in files:
        cleaned = strip_code(f.read_text(encoding="utf-8"))
        for raw_target in link_re.findall(cleaned):
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = unquote(raw_target.split("#", 1)[0])
            if not target_no_anchor:
                continue
            if any(tok in target_no_anchor for tok in ("<", ">", "NNNN")):
                continue
            checked += 1
            cand_rel = (f.parent / target_no_anchor).resolve()
            cand_root = (ROOT / target_no_anchor).resolve()
            if not (cand_rel.exists() or cand_root.exists()):
                fail(f"Broken link in {f.relative_to(ROOT)}: {raw_target}")
                broken += 1
    if broken == 0:
        ok(f"Relative markdown links valid ({checked} checked)")


def main() -> int:
    check_agents_md()
    check_symlinks()
    check_rules()
    check_skills()
    check_learnings()
    check_links()

    print()
    print(f"Summary: {len(ERRORS)} failure(s), {len(WARNINGS)} warning(s)")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    sys.exit(main())
