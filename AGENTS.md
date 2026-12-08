## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on `JGXC100/PA_Agent` (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.

### Testing & standards

Run `./scripts/ci_test.sh` for the CI-parity baseline suite (works in git worktrees with `QT_QPA_PLATFORM=offscreen` and `tests/baseline_deselects.txt`; pass pytest paths to run targeted tests). For headless gotchas and opt-in suites, see `docs/agents/testing.md`. Code-review standards live in `CODING_STANDARDS.md`.

## Git workflow

After every change, automatically commit and push to the current branch on `origin` (`JGXC100/PA_Agent`) without asking, using a concise conventional-commit message. Land changes onto `main` via PR unless the user explicitly asks to push straight to `main`. Note: `docs` is ignored by the user's global gitignore, so use `git add -f` for files under `docs/`.
