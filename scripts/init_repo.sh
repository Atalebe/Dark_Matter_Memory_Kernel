#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/Atalebe/Dark_Matter_Memory_Kernel"

echo "[INFO] Initializing git repo (if needed)..."
if [ ! -d .git ]; then
  git init
fi

git branch -M main

echo "[INFO] Adding remote origin (if missing)..."
if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "${REPO_URL}"
fi

echo "[INFO] First commit..."
git add -A
git commit -m "Initial commit: DM memory kernel scaffold (Run 1 pipeline)" || true

echo "[INFO] Pushing to GitHub..."
git push -u origin main
