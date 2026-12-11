# OpenCode Rules

## Global Instructions

All source code, documentation, logs, comments, commit messages must be in English

After each file creation or modification, perform:

- git add
- git commit -m "<human readable message>"

Commits must be small, atomic, and traceable

No hidden state outside the repository

No generated binaries committed

Exception: `frontend/dist` (the built Vue UI) **is** committed, deliberately,
so the Python runtime needs no Node.js. Regenerate it with
`./scripts/frontend.sh build` and commit the result; CI fails if it drifts from
source.

Python version: >=3.10