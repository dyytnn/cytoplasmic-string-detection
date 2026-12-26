#!/usr/bin/env bash
# Run with bash setup_models.sh [ultralytics|rf-detr|all] in a virtual environment.
# For separate environments, run once per model family with its environment active.
set -euo pipefail
cd "$(dirname "$0")"

install_model() {
    local repo="models/$1" patch="$PWD/patches/$2"
    git submodule update --init --depth 1 -- "$repo"
    if git -C "$repo" apply --check "$patch" 2>/dev/null; then
        git -C "$repo" apply "$patch"
    else
        git -C "$repo" apply --reverse --check "$patch"
    fi
    python -m pip install -e "./$repo"
}

case "${1:-all}" in
    ultralytics|rf-detr|all) ;;
    *) printf '%s\n' "Usage: bash setup_models.sh [ultralytics|rf-detr|all]" >&2; exit 2 ;;
esac
if [[ "${1:-all}" != rf-detr ]]; then
    install_model ultralytics ultralytics-8.4.14-local-modifications.patch
fi
if [[ "${1:-all}" != ultralytics ]]; then
    install_model rf-detr rf-detr-drop-path.patch
fi
python -m pip install shapely tqdm pyyaml opencv-python
