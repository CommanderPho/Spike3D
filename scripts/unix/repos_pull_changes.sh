#!/bin/bash

# Get the script's directory and calculate project root and parent directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPIKE3D_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PARENT_DIR="$(cd "$SPIKE3D_DIR/.." && pwd)"

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        -h|--help)
            echo "Usage: $0 [--force]"
            echo "  --force  If a repo has uncommitted changes, show them and prompt to stash before pull"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: $0 [--force]" >&2
            exit 1
            ;;
    esac
done

pull_repo() {
    local name="$1"
    local dir="$2"

    cd "$dir" || { echo "Failed to cd into $dir" >&2; return 1; }
    echo "============= $name:"

    if [ "$FORCE" -eq 1 ]; then
        if ! git diff --quiet || ! git diff --cached --quiet || [ -n "$(git ls-files --others --exclude-standard)" ]; then
            echo "Uncommitted changes in $name:"
            git status --short
            echo ""
            git diff --stat
            echo ""
            read -r -p "Press [Enter] to stash changes in $name and pull (Ctrl+C to abort)... "
            git stash push -u -m "repos_pull_changes --force $(date '+%Y-%m-%d %H:%M:%S')"
        fi
    fi

    git pull
}

pull_repo "NeuroPy" "$PARENT_DIR/NeuroPy/"
pull_repo "pyPhoCoreHelpers" "$PARENT_DIR/pyPhoCoreHelpers/"
pull_repo "pyPhoPlaceCellAnalysis" "$PARENT_DIR/pyPhoPlaceCellAnalysis/"
pull_repo "Spike3D" "$SPIKE3D_DIR/"
echo "done with all."
