# Recipient Publish Guide

This codebase was deliberately **not pushed to the developing session's personal GitHub account** (explicit instruction received mid-build). Everything below is for the intended project owner to run themselves.

## 1. Create your own GitHub repository

```bash
cd Project/                      # the folder inside this submission containing this README
git init                         # if not already a git repo (it already has local history if you received the dev workspace as-is)
git branch -M main
gh repo create <your-org-or-username>/<repo-name> --private --source=. --remote=origin
# or create it on github.com manually, then:
git remote add origin https://github.com/<you>/<repo-name>.git
git push -u origin main
```

## 2. Trigger and verify CI/CD

The workflow is already committed at `.github/workflows/ci.yml` and will run automatically on your first push to `main` (or on a pull request). To verify and capture evidence:

```bash
gh run list --branch main --limit 1
gh run view <run-id> --json conclusion,headSha,url
```
Take a screenshot of the green run page at the URL `gh run view` prints - that is your genuine `01_CI_CD_Pipeline.png` evidence. Do not substitute a screenshot of the YAML file itself.

## 3. Deploy to Vercel under your own account

This project was validated with a **direct CLI deploy** (not Git-integration), so it is not tied to any particular GitHub account:

```bash
npm install -g vercel        # or use `npx vercel` without installing globally
vercel login
cd Project/
vercel --prod
```
Vercel will print your production URL. Open it, click through the dashboard, Policy Q&A, and Multi-Agent Assistant tabs, and capture `03_Vercel_Deployment.png` / `04_Live_Dashboard.png` / `05_RAG_Citations.png` / `06_Multi_Agent_Demo.png` from the real deployed page (not localhost).

If you prefer Vercel's GitHub Git-integration instead of the CLI, that also works once step 1 is done - just import the repository from the Vercel dashboard and it will auto-deploy on every push.

## 4. Update the submission links

Edit `Submission_Links.md` with:
- Your repository URL and visibility
- The commit SHA you deployed
- The GitHub Actions run URL and conclusion
- Your Vercel production URL

## 5. Re-run the test suite against your own clone (recommended)

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest -v
```
All 130 tests should pass identically to the log in `docs/VERIFICATION.md`, since nothing in the test suite depends on account identity.
