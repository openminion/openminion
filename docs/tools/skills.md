# Skills

Skill ingest stages an immutable version. It does not admit or activate
that version. When ingest reports `admission.pending`, save the returned
skill ID and version hash: the staged version remains inactive and
non-selectable until an operator admits that exact version.

## Pending project skills

Project scope is bound to one repository root. After ingesting a project
skill, inspect it with the same repository root:

```bash
openminion skill ingest \
  --file /path/to/repository/.agents/skills/my-skill/SKILL.md \
  --scope project \
  --repository-root /path/to/repository

openminion skill list \
  --repository-root /path/to/repository \
  --json
```

The repository-qualified list reports staged versions under
`pending_versions`. A default `skill list` does not include project
skills bound to that repository, so an empty default list does not mean
the ingest was lost.

While a version is pending, versionless lookup resolves only an active
admitted version. As a result, `skill show`, `skill validate`, and
`skill debug` can return `NOT_FOUND` for the skill ID even though the
staged version exists. Inspect the staged version explicitly:

```bash
openminion skill show RETURNED_ID --version RETURNED_VERSION
openminion skill validate RETURNED_ID --version RETURNED_VERSION
openminion skill debug RETURNED_ID --version RETURNED_VERSION
```

Use the ID and hash returned by ingest, or the corresponding
`pending_versions` entry from the repository-qualified list. Do not
substitute the bundle folder name for the returned ID.

## Admit a pending version

Admission is a separate operator action against one exact staged
version. For a skill's first admission, the expected active version is
`none`:

```bash
openminion skill admit \
  --skill-id RETURNED_ID \
  --version-hash RETURNED_VERSION \
  --expected-active-version-hash none \
  --target-status verified \
  --reason "Reviewed this repository procedure"
```

For an update, pass the current active hash instead of `none`. Admission
also requires verification: embedded verification rules, or the complete
`--verification-check`, `--verification-result passed`, and
`--verification-evidence-ref` evidence set where that route is allowed.
A reason alone is not verification. Run `openminion skill admit --help`
for the current options.

Until admission succeeds, the pending version is not selectable. If a
previously admitted version exists, it remains active while the new
version is pending.

## Troubleshooting

| Observation | Meaning | Next step |
| --- | --- | --- |
| Ingest succeeds with `admission.pending` | The version is staged, not active | Save the returned ID and hash, then review and admit that exact version |
| Default `skill list` is empty after project ingest | Project skills require their repository binding in list output | Run `skill list --repository-root /path/to/repository --json` and check `pending_versions` |
| Versionless `show`, `validate`, or `debug` returns `NOT_FOUND` | No active admitted version resolved for that ID | Repeat the command with `--version RETURNED_VERSION` |
| Repository-qualified list shows the version as pending | Ingest succeeded and admission is still required | Admit the exact hash; pending versions remain inactive until then |

See [Skill maintenance](../skill-maintenance.md) for repository binding,
verification, rollback, and the wider lifecycle contract.
