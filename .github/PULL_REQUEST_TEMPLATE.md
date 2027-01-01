## Summary

- What changed and why:
- If adding a model:
  - Hugging Face repo URL:
  - License:
  - Gated (requires `HF_TOKEN`): yes / no
  - Recommended default thresholds source:

## Verification Checklist

- [ ] `python -m unittest discover -s tests -v` passes offline
- [ ] `python scripts/validate_catalog.py --check-version-sync` passes
- [ ] `python scripts/export_openapi.py --check` passes
- [ ] If adding or changing a model/backend, ran `python scripts/smoke_test_model.py --model <id>` against real weights
- [ ] Checked model license terms (GPL-3.0, MIT, Apache-2.0, non-commercial, etc.) and documented any restrictions
- [ ] Added the `breaking-api` label if any route, parameter, or response field was removed or retyped
- [ ] Noted any new `group` key that may benefit from UI translations in `farterrogator` (`settings.backend.families.<group>`)
