## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on `JGXC100/PA_Agent` (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Git workflow

After every change, automatically commit and push to `origin` (`JGXC100/PA_Agent`) without asking. Use a concise conventional-commit message. Note: `docs` is ignored by the user's global gitignore, so use `git add -f` for files under `docs/`.
