Closes #1105.

Updated per the [#1105 review](https://github.com/openminion/openminion/issues/1105): kept at the existing declaration/registration boundary, no new policy classifier, no warn-and-continue fallback, dangerous precedence untouched.

## Compatibility table (the required explicit table)

Measured on DEV before this change (real decorator -> `tool_family_spec` -> `derive_tool_specs` -> `derive_tool_risk_spec` path, not the stand-in), and after this change:

| Input | Before (0.1.26 / DEV 8b627058) | After this PR |
|---|---|---|
| omitted (`None`) | `decl=None`, family default **WRITE_SAFE** -> write class | unchanged (no error, family default preserved) |
| `""` (empty) | normalized to `""` -> fell through to generic **write** class at policy time | **rejected** with `ValueError` pointing at the family default for authors who meant "no explicit scope" |
| `"read_only"` (lowercase) | normalized to READ_ONLY -> read class | unchanged (normalized to `READ_ONLY`) |
| `"READ_ONLY"` / `"WRITE_SAFE"` / `"POWER_USER"` / `"UI_AUTOMATION"` | classified per branch | unchanged (accepted, normalized to uppercase) |
| `"READ_ONLYY"` (casing-correct typo) | accepted -> generic **write/unknown** class, no signal | **rejected** with `ValueError` naming the tool and valid set |
| `dangerous=True` with any scope | destructive, `default_confirm=True` | unchanged (dangerous precedence untouched -- validated by existing tests) |

## Implementation

`openminion/tools/decorator.py::_decorate` validates `min_scope` against the documented `Scope` literal via `typing.get_args(Scope)` -- the valid set derives from the type, so the check cannot drift -- and normalizes case. `None` short-circuits (family default path preserved exactly).

## Tests

`tests/tools/test_decorator.py` (38 passing):

- casing-correct typo rejected, naming tool + valid set
- lowercase normalized to `READ_ONLY`
- `None` + valid values accepted; omitted keeps `min_scope=None` and family default `WRITE_SAFE`
- empty string rejected with the family-default hint (the one intentional compatibility change; called out here per review)
- `dangerous=True` precedence: existing destructive-classification tests unchanged and passing

## Explicitly not done (per review)

- No spell guessing, no silent scope substitution, no warn-and-continue.
- No new policy classifier or permission relaxation; `derive_tool_risk_spec` untouched.
- Family overrides and canonical scope owner untouched.
- No claim that the twelve classification cases prove or disprove live permission bypass -- this is a declaration-validation fix at the authoring boundary.
