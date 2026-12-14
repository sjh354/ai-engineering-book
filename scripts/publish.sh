#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "$(git status --porcelain)" ]]; then
  echo "커밋하지 않은 변경이 있습니다." >&2
  exit 1
fi
git fetch --quiet origin
if [[ -z "$(git branch -r --contains HEAD)" ]]; then
  echo "HEAD를 먼저 push해야 합니다." >&2
  exit 1
fi

tag="${1:-$(date +%Y.%m.%d-%H%M)}"
quarto render
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
tar -czf "$tmp/book.tar.gz" -C _book .
gh release create "$tag" "$tmp/book.tar.gz" --target "$(git rev-parse HEAD)" --title "$tag" --notes "" --latest
