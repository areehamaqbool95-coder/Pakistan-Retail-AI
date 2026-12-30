# Publishing Record and Maintenance Guide

## Current status

This repository is **already published** under the intended project owner's own GitHub account and deployed to their own Vercel account - see `Submission_Links.md` for the exact URL, commit SHA, and CI run. Nothing below needs to be done again unless you are re-publishing from scratch (a fresh clone, a different account, or recovering from a lapsed authorization).

For a short while during setup, pushing `.github/workflows/ci.yml` was blocked because the GitHub CLI's OAuth token only carried `repo`/`gist`/`read:org` scopes, not `workflow` (GitHub refuses to accept a workflow-file push without that scope, regardless of repository permissions). That was resolved with:
```bash
gh auth refresh --hostname github.com --scopes workflow
# follow the one-time device code prompt, then:
git push origin main
```
If authorization ever lapses again (token expiry, a new machine, etc.), re-run the same two commands.

## If you ever need to re-publish from a fresh clone

### 1. Create the GitHub repository
```bash
cd Project/
git branch -M main
gh repo create <your-org-or-username>/<repo-name> --private --source=. --remote=origin
git push -u origin main
```

### 2. Verify CI
```bash
gh run list --branch main --limit 1
gh run view <run-id> --json conclusion,headSha,url
```
A genuine `01_CI_CD_Pipeline.png` is a screenshot of the actual green run page at that URL - never a screenshot of the YAML source file itself.

### 3. Deploy to Vercel
```bash
npx vercel login
cd Project/
npx vercel --prod
```
This was validated as a **direct CLI deploy** (no GitHub Git-integration), so the deployment is not tied to any particular GitHub account and can be re-deployed or transferred independently. Open the printed production URL and click through every tab (Overview, Sales, Complaints, Classifier, Policy Q&A, Multi-Agent Assistant) before trusting the deployment.

### 4. Update `Submission_Links.md`
Record the new repository URL/visibility, commit SHA, Actions run URL/conclusion, and Vercel production URL.

### 5. Re-run the test suite
```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest -v
```
The full suite should pass identically to the log in `docs/VERIFICATION.md`, since nothing in it depends on account identity.

## Evaluator access

As of 2026-12-31 the repository is **public** (made so with the account owner's explicit approval after a final security/privacy/git-history audit - see `docs/VERIFICATION.md` section 12); no access-granting step is needed. See `docs/EVALUATOR_ACCESS.md` for the private-repo access options kept as reference in case it is ever reverted.
