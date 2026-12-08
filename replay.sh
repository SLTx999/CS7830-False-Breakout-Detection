#!/usr/bin/env bash
set -euo pipefail

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ $# -gt 1 ]]; then
    die "Usage: bash replay.sh [path-to-extracted-Pilot-Final]"
fi

bundle_dir="$(cd -- "${1:-$(dirname -- "${BASH_SOURCE[0]}")}" && pwd -P)"
code_dir="$bundle_dir/Experiments/RealMarket"
venv_dir="$bundle_dir/.venv-replay"
venv_python="$venv_dir/bin/python"

[[ -f "$code_dir/requirements.txt" && -f "$bundle_dir/Data/MarketInputs/prices.parquet" ]] ||
    die "Use the complete extracted Pilot-Final folder, including Data/MarketInputs."

# Keep inherited shell settings from pointing the replay at a different Python installation.
unset PYTHONHOME PYTHONPATH

is_python_312() {
    "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' >/dev/null 2>&1
}

if ! is_python_312 "$venv_python"; then
    if [[ -f "$venv_dir/pyvenv.cfg" ]]; then
        die "The replay environment at $venv_dir is no longer usable. Move it aside and rerun this command to recreate it."
    fi

    base_python="${REPLAY_PYTHON:-}"
    if [[ -n "$base_python" ]]; then
        is_python_312 "$base_python" || die "REPLAY_PYTHON must point to a working Python 3.12 interpreter."
    else
        for candidate in python3.12 /opt/homebrew/opt/python@3.12/bin/python3.12 \
            /usr/local/opt/python@3.12/bin/python3.12 python3; do
            if is_python_312 "$candidate"; then
                base_python="$candidate"
                break
            fi
        done
        [[ -n "$base_python" ]] || die "Python 3.12 was not found. On macOS with Homebrew, run brew install python@3.12, then rerun this script. You can also set REPLAY_PYTHON to the absolute path of an existing Python 3.12 interpreter."
    fi

    printf 'Creating a replay environment at %s\n' "$venv_dir"
    if ! "$base_python" -m venv "$venv_dir"; then
        die "Python could not finish creating $venv_dir. Check the error above, move any incomplete directory aside, and rerun the script."
    fi
fi

printf 'Checking dependencies with %s\n' "$venv_python"
"$venv_python" -m pip --disable-pip-version-check install --quiet -r "$code_dir/requirements.txt" \
    pypdfium2==5.13.0 Pillow==13.0.0
"$venv_python" -m pip --disable-pip-version-check check

mkdir -p "$bundle_dir/replays"
run_dir="$(mktemp -d "$bundle_dir/replays/replay-$(date +%Y%m%d-%H%M%S).XXXXXX")"
printf 'Saving this replay in %s\n' "$run_dir"

cd -- "$code_dir"
export OPENBLAS_NUM_THREADS=1

"$venv_python" -B build_events.py --output "$run_dir/Events"
"$venv_python" -B run_experiment.py --events "$run_dir/Events" --output "$run_dir/Results"
"$venv_python" -B verify_market.py --events "$run_dir/Events" --results "$run_dir/Results" \
    --receipt "$run_dir/Verification.json"
"$venv_python" -B compare_models.py --events "$run_dir/Events" --baseline "$run_dir/Results" \
    --output "$run_dir/ModelComparison"
"$venv_python" -B verify_model_comparison.py --events "$run_dir/Events" --baseline "$run_dir/Results" \
    --comparison "$run_dir/ModelComparison" --receipt "$run_dir/ModelComparisonVerification.json"
"$venv_python" -B analyze_followups.py --events "$run_dir/Events" --baseline "$run_dir/Results" \
    --comparison "$run_dir/ModelComparison" --output "$run_dir/FollowUpResults.json"
"$venv_python" -B render_evidence.py --events "$run_dir/Events" --results "$run_dir/Results" \
    --verification "$run_dir/Verification.json" --figures "$run_dir/Figures" --report "$run_dir/Evidence.pdf"
"$venv_python" -B verify_report.py --results "$run_dir/Results" --figures "$run_dir/Figures" \
    --report "$run_dir/Evidence.pdf"
"$venv_python" -B render_paper_figures.py --results "$run_dir/Results" --figures "$run_dir/Figures" \
    --comparison "$run_dir/ModelComparison"

printf '\nReplay complete. Results, figures, and verification receipts are in:\n%s\n' "$run_dir"
