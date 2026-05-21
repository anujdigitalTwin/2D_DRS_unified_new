# Git & Deployment Workflow

## Core Rule

**`main` is always production-ready.** No one pushes directly to `main`. Every change goes through a branch and a pull request.

---

## Branch Strategy

### Branch Types

| Branch | Pattern | Purpose |
|---|---|---|
| Feature | `feat/<short-description>` | New functionality |
| Bug fix | `fix/<short-description>` | Bug fixes |
| Hotfix | `hotfix/<short-description>` | Urgent production fixes |
| Chore | `chore/<short-description>` | Deps, config, non-functional changes |

### Examples
```
fix/drs-timeout-crash
hotfix/gpu-oom-on-large-batch
chore/upgrade-torch-2.3
```

---

## Day-to-Day Workflow

### 1. Start from an up-to-date main

```bash
git checkout main
git pull origin main
git checkout -b feat/your-feature
```

### 2. Commit often, with clear messages

```bash
git add <specific-files>
git commit -m "feat: add vehicle confidence threshold config"
```

Commit message format: `<type>: <short description>`
Types: `feat`, `fix`, `hotfix`, `chore`, `refactor`, `docs`

### 3. Push your branch and open a PR

```bash
git push origin feat/your-feature
```

Then open a Pull Request on GitHub against `main`.

### 4. PR Requirements before merge

- At least **1 approval** from a teammate
- No unresolved comments
- Branch is up to date with `main` (rebase or merge main in if behind)
- The PR description explains **what** changed and **why**

### 5. Merge and clean up

Once approved, **squash and merge** into `main`. Delete the branch after merge.

---

## Keeping main Production-Ready

- Never force-push to `main`
- Never commit directly to `main` — even for "small fixes"
- If `main` is broken, that is a P0 — stop all other work and fix it via a `hotfix/` branch
- The CI health check (`/health` endpoint) is the source of truth — if it fails, the deploy fails

---

## Deploying to the E2E Server

Deployments are **manual and intentional** — there is no auto-deploy on push.

### Steps

1. Make sure your changes are merged into `main`
2. Go to the GitHub repo → **Actions** tab
3. Select **"Deploy to E2E Server"** from the left sidebar
4. Click **"Run workflow"** → choose branch `main` → **"Run workflow"**
5. Watch the logs — the workflow will:
   - SSH into the server as `github-deploy`
   - Pull the latest code from `main`
   - Rebuild the Docker image
   - Restart the container
   - Print container status

### If the deploy fails

- Check the Actions log — the failing step will be highlighted in red
- SSH into the server and run `docker compose logs --tail=100` to see app-level errors
- Fix the issue on a branch, get it merged, then re-run the workflow

### Never do this

```bash
# Do NOT SSH into the server and manually edit code
# Do NOT run git pull or docker compose manually to "quick fix" production
# All changes must go through a PR and the workflow
```

---

## Quick Reference

```
main        → always deployable, protected
feat/*      → new features
fix/*       → bug fixes
hotfix/*    → urgent fixes for production issues
chore/*     → non-functional changes
```

```
Branch → PR → Review → Squash merge to main → Run workflow → Deploy
```
