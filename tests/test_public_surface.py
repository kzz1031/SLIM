from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_research_names_are_confined_to_compatibility_docs():
    forbidden = ("starVLA", "XMoT", "DINOXMoT")
    allowed = {
        ROOT / "slim/compat/legacy.py",
        ROOT / "docs/migration.md",
        ROOT / "NOTICE",
        ROOT / "reproducibility/source_manifest.json",
    }
    violations = []
    for path in (ROOT / "slim").rglob("*.py"):
        if path in allowed:
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                violations.append((str(path.relative_to(ROOT)), token))
    assert not violations
