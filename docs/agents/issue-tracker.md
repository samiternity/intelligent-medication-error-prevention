# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues in `samiternity/intelligent-medication-error-prevention`. Use the `gh` CLI for all operations.

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`
- **Read an issue**: `gh issue view <number> --json number,title,body,labels,comments`
- **List issues**: `gh issue list --state open --json number,title,body,labels,comments`
- **Blocking**: Tracked via GitHub native issue dependencies (`gh api --method POST repos/samiternity/intelligent-medication-error-prevention/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`) and mirrored in the issue `## Blocked by` section.
- **Close**: Post summary comment via `gh issue comment <number> --body "..."`, then `gh issue close <number>`.

## Pull requests as a triage surface

**PRs as a request surface: no.**
