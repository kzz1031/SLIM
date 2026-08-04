import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_research_names_are_confined_to_compatibility_docs():
    forbidden = ("starVLA", "XMoT", "DINOXMoT")
    allowed = {
        ROOT / "slim/compat/legacy.py",
        ROOT / "docs/migration.md",
        ROOT / "NOTICE",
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


def test_canonical_recipe_matches_published_configs():
    recipe_path = ROOT / "reproducibility/canonical_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))

    assert recipe["release"]["canonical_implementation_commit"] == (
        "454caffb5d7b67e8c0a6152176062f7e1e478360"
    )
    for stage in ("stage1", "stage2"):
        config = recipe["configs"][stage]
        config_path = ROOT / config["path"]
        digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
        assert digest == config["sha256"]

    assert recipe["training"]["hardware"]["global_batch_size"] == 128
    assert recipe["evaluation"]["libero"]["total_rollouts"] == 2000
    assert recipe["evaluation"]["libero_plus"]["total_rollouts"] == 10030


def test_tracked_public_files_have_no_internal_defaults():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT
    ).decode().split("\0")
    forbidden = (
        "/" + "share/project/",
        "kzz-fudan" + "-university",
        "calvin_" + "xmot_jepa",
    )
    text_suffixes = {
        ".json", ".md", ".py", ".sh", ".toml", ".txt", ".yaml", ".yml"
    }
    violations = []
    for relative in tracked:
        if not relative:
            continue
        path = ROOT / relative
        if path.suffix not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                violations.append((relative, token))
    assert not violations
