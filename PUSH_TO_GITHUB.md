# Pushing this folder to GitHub

Run these steps in your own cluster terminal, the one you have pushed from before. Claude Code's session does not
have your GitHub credentials.

Target repository: https://github.com/thiagoviegas06/SLT_Tracker

## 1. Go to the folder

```bash
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/p3
```

`git init` has already been run here, on branch `main`. Nothing is committed yet.

## 2. Set your name and email (only if git asks)

If your other repo set these for that repo only, `git commit` will stop with "Please tell me who you are". In that case
run:

```bash
git config user.name "Thiago Viegas"
git config user.email "<the email you use on GitHub>"
```

## 3. Stage and check

```bash
git add -A
git status --short | head -40
```

The list should show only project files. LaTeX build files (`.aux`, `.log`, `.out`) are excluded by `.gitignore`.

## 4. Commit

```bash
git commit -m "SLT tracking: DL Project 3 code, results, figures and report" \
           -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

The second `-m` line acknowledges the coding assistant, as the course asks. You can leave it out.

## 5. Add the remote and push

Over HTTPS:

```bash
git remote add origin https://github.com/thiagoviegas06/SLT_Tracker.git
git push -u origin main
```

If your earlier pushes used SSH, use this remote instead:

```bash
git remote add origin git@github.com:thiagoviegas06/SLT_Tracker.git
git push -u origin main
```

If you push over HTTPS and git asks for a password, paste a GitHub personal access token, not your account password.
The folder is 14 MB and no single file is near GitHub's 100 MB limit.

## If something goes wrong

| Message | Fix |
|---|---|
| `remote origin already exists` | `git remote set-url origin <url>` |
| `rejected ... fetch first` (the GitHub repo was created with a README or licence) | `git pull --rebase origin main`, then `git push -u origin main` |
| `Permission denied (publickey)` | Use the HTTPS remote, or add your SSH key to GitHub |
| `Authentication failed` | Use a personal access token as the password |

## 6. After pushing

- Open https://github.com/thiagoviegas06/SLT_Tracker and check that the README renders.
- Check that the repository is public, or that your professor has access.
- The report links to this repository on page 1 (`report/report.pdf`).
