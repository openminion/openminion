from pathlib import Path


def test_pending_skill_guidance_covers_repository_qualified_lookup() -> None:
    doc = (
        Path(__file__).resolve().parents[2] / "docs" / "tools" / "skills.md"
    ).read_text(encoding="utf-8")

    for required in (
        "admission.pending",
        "pending_versions",
        "skill list",
        "--repository-root /path/to/repository",
        "skill show RETURNED_ID --version RETURNED_VERSION",
        "skill validate RETURNED_ID --version RETURNED_VERSION",
        "skill debug RETURNED_ID --version RETURNED_VERSION",
        "skill admit",
        "--expected-active-version-hash none",
        "not selectable",
    ):
        assert required in doc
