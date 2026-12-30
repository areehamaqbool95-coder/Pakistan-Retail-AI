# Evaluator Access

**Update (2026-12-31)**: following a final security/privacy/git-history audit that found no secrets, no real customer PII, and no license conflicts, the project owner explicitly approved making this repository **public**. No access-granting step is required - any evaluator can open https://github.com/areehamaqbool95-coder/Pakistan-Retail-AI and the Actions tab directly, with no GitHub account or authentication needed. The options below are retained as reference in case the repository is ever reverted to private.

---

The GitHub repository was **private** and stayed that way unless the project owner explicitly approved changing its visibility. This document describes how to grant a specific evaluator read access without making the repository public.

## Option 1 - Add the evaluator as a collaborator (recommended for a single named evaluator)

If the evaluator has a GitHub account:
```bash
gh repo add-collaborator areehamaqbool95-coder/Pakistan-Retail-AI <evaluator-github-username> --permission read
```
Or via the web UI: open the repository -> **Settings** -> **Collaborators and teams** -> **Add people** -> enter the evaluator's GitHub username or email -> choose **Read** access -> send the invite. The evaluator must accept the invitation (sent to their GitHub notifications/email) before they can view the repository; it remains private to everyone else throughout.

To revoke access afterward:
```bash
gh api -X DELETE repos/areehamaqbool95-coder/Pakistan-Retail-AI/collaborators/<evaluator-github-username>
```

## Option 2 - Deploy key or fine-grained Personal Access Token (for an automated grading pipeline, not a human reviewer)

If the evaluator's process needs programmatic (not human/browser) read access:
```bash
gh api repos/areehamaqbool95-coder/Pakistan-Retail-AI/keys -f title="Evaluator read-only key" -f key="<evaluator's public SSH key>" -F read_only=true
```
This grants read-only clone/fetch access via that specific SSH key, scoped to this one repository, without adding a collaborator account.

## Option 3 - Time-boxed visibility change (only with explicit owner approval)

Temporarily making the repository public is **not** done by default and requires the project owner's explicit, separate approval each time - this submission does not do this automatically. If approved:
```bash
gh repo edit areehamaqbool95-coder/Pakistan-Retail-AI --visibility public
# ... evaluator reviews ...
gh repo edit areehamaqbool95-coder/Pakistan-Retail-AI --visibility private   # revert afterward
```

## What the evaluator can see once granted access

- Full commit history (`git log`), including every commit made during development with real, non-placeholder authorship.
- `.github/workflows/ci.yml` and the Actions run history (**Actions** tab) - the actual CI run(s) triggered on push, with logs and the uploaded test/pipeline artifact bundle.
- The complete source tree, matching the packaged `Pakistan_Retail_AI_Final_Submission.zip` exactly at the commit SHA recorded in `Submission_Links.md`.

No secrets, `.env` values, or credentials are present in the repository at any point in its history (verified in `docs/VERIFICATION.md`, section 8).
