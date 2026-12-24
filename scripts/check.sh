#!/usr/bin/env bash
#
# check.sh — run lint + unit tests the way CI does, scoped to what changed.
#
# Why this exists
# ---------------
# CI (.github/workflows/unit-tests.yml) runs each package's suite from a
# specific environment (root env vs the package's own env, with markers and
# env vars that differ per package). Re-deriving that mapping by hand every
# time is exactly the kind of tribal knowledge that rots; this script IS the
# mapping — when CI changes, change the runner table here in the same PR.
# The /check skill documents when to run which mode and how to read
# failures; /env-doctor fixes environment-shaped failures.
#
# Usage
# -----
#   ./scripts/check.sh                  # lint changed files + test changed packages
#   ./scripts/check.sh --lint           # lint only
#   ./scripts/check.sh --all            # lint everything + all locally runnable suites
#   ./scripts/check.sh GeecsBluesky …   # explicit package list (skips change detection)
#   ./scripts/check.sh --base <ref>     # diff against <ref> instead of auto-picking
#   ./scripts/check.sh --dry-run        # show the plan without running anything
#
# Change detection: tracked changes (committed, staged, unstaged) against the
# merge-base with the nearest integration branch (fewest commits since
# merge-base; candidates in pick_base mirror CONTRIBUTING.md § Branch
# topology); override with --base. Untracked files are deliberately
# invisible until `git add`ed — a scratch file inside a package must not
# trigger its whole suite.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# CI mapping (keep in sync with .github/workflows/unit-tests.yml):
#   root env  — root tests/ + these packages, marker "not integration and not gui"
#   own env   — these packages run their suite from inside the package dir
#
# Note the deliberate asymmetry with CI's own selection
# (scripts/ci_select.py): this script runs the suites of the packages you
# TOUCHED, while CI additionally runs everything that DEPENDS on them. That
# is the right split — here you want the fastest signal on the code under
# your hands; CI is the backstop that has to catch a foundational change
# breaking a dependent. So a green check.sh is not a promise that CI is
# green, and never was.
ROOT_ENV_PKGS="GEECS-Analysis ScanAnalysis GEECS-Data-Utils GEECS-Schemas"
OWN_ENV_PKGS="GeecsScreens GeecsBluesky GeecsCAGateway GeecsPvaGateway GEECS-Core GEECS-DataPortal GEECS-LogTriage GEECS-MCP GeecsLogbook GeecsScanner GeecsWebTheme GeecsArchiver GeecsCanopy GeecsControlRoom GeecsConfigurator GeecsTroubleshoot GeecsAnalysisWorker GeecsLiveAnalysis GeecsFrameRelay GEECS-Interlocks"

MODE="changed"      # changed | all | lint
BASE=""
DRY_RUN=0
EXPLICIT_PKGS=""

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --all)     MODE="all" ;;
        --lint)    MODE="lint" ;;
        --base)    BASE="${2:?--base needs a ref}"; shift ;;
        --dry-run) DRY_RUN=1 ;;
        -h|--help) usage; exit 0 ;;
        -*)        echo "check.sh: unknown option $1" >&2; usage >&2; exit 2 ;;
        *)         EXPLICIT_PKGS="$EXPLICIT_PKGS $1" ;;
    esac
    shift
done

contains() {  # contains "list of words" word
    case " $1 " in *" $2 "*) return 0 ;; *) return 1 ;; esac
}

pick_base() {
    # The named candidates mirror CONTRIBUTING.md § Branch topology (the
    # canonical copy; post-M6 the mainline is master). Deleted branches are
    # skipped by the rev-parse guard, so this degrades to origin/HEAD (the
    # default branch) with no edit required.
    best=""
    best_n=999999
    for c in origin/HEAD origin/master; do
        git rev-parse --verify -q "$c" >/dev/null || continue
        mb="$(git merge-base HEAD "$c" 2>/dev/null)" || continue
        n="$(git rev-list --count "$mb..HEAD")"
        if [ "$n" -lt "$best_n" ]; then
            best_n="$n"
            best="$c"
        fi
    done
    echo "$best"
}

# --- Work out the changed-file set and the suites it implies -----------------
CHANGED=()          # changed files, NUL-delimited source (space-safe)
UNITS=""            # suites to run: "root-tests" and/or package names
UNCOVERED=""        # touched packages with no CI-mirrored suite

add_unit() { contains "$UNITS" "$1" || UNITS="$UNITS $1"; }

if [ -n "$EXPLICIT_PKGS" ]; then
    for p in $EXPLICIT_PKGS; do
        p="${p%/}"
        if contains "$ROOT_ENV_PKGS $OWN_ENV_PKGS" "$p" || [ "$p" = "root-tests" ]; then
            add_unit "$p"
        else
            echo "check.sh: '$p' is not a testable package (know: root-tests $ROOT_ENV_PKGS $OWN_ENV_PKGS)" >&2
            exit 2
        fi
    done
elif [ "$MODE" = "all" ]; then
    UNITS="root-tests $ROOT_ENV_PKGS"
    for p in $OWN_ENV_PKGS; do
        if [ -d "$p" ]; then
            UNITS="$UNITS $p"
        fi
    done
else
    [ -n "$BASE" ] || BASE="$(pick_base)"
    if [ -z "$BASE" ]; then
        echo "check.sh: no base branch found (no origin/HEAD or origin/master); use --base" >&2
        exit 2
    fi
    MB="$(git merge-base HEAD "$BASE")"
    while IFS= read -r -d '' f; do
        CHANGED+=("$f")
    # --no-renames: with rename detection on, --name-only prints only a
    # rename's destination, so a cross-package move would never test the
    # source package. Same reason as scripts/ci_select.py's diff.
    done < <(git diff --name-only --no-renames -z "$MB")
    for f in ${CHANGED[@]+"${CHANGED[@]}"}; do
        # Any web surface the theme guard walks runs the guard too, even
        # when changed-mode would otherwise pick only its own package.
        # Matched by EXTENSION, not by a list of directories: the directory
        # list here and in ci_select.py had already drifted past all three
        # GeecsScanner surfaces the guard walks. The theme suite is seconds,
        # so over-selecting on any web asset beats a list that rots.
        case "$f" in
            *.html|*.css|*.js)
                [ -d GeecsWebTheme ] && add_unit GeecsWebTheme ;;
        esac
        top="${f%%/*}"
        if [ "$top" = "tests" ]; then
            add_unit "root-tests"
        elif contains "$ROOT_ENV_PKGS $OWN_ENV_PKGS" "$top"; then
            if [ -d "$top" ]; then
                add_unit "$top"
            fi
        elif [ -f "$top/pyproject.toml" ]; then
            contains "$UNCOVERED" "$top" || UNCOVERED="$UNCOVERED $top"
        fi
        # everything else (scripts/, .github/, .claude/, docs/, Planning/…) → lint only
    done
fi

# --- Plan ---------------------------------------------------------------------
echo "== check.sh plan"
if [ -n "$EXPLICIT_PKGS" ]; then
    echo "   scope: explicit packages"
elif [ "$MODE" = "all" ]; then
    echo "   scope: --all (every locally runnable suite)"
else
    echo "   scope: changed vs $BASE (${#CHANGED[@]} tracked files; untracked ignored until git add)"
fi
echo "   lint : ${MODE}$( [ "$MODE" = "lint" ] && echo " (lint only)" )"
echo "   suites:$( [ "$MODE" = "lint" ] && echo " (none)" || echo "${UNITS:- (none — nothing testable changed)}" )"
for p in $UNCOVERED; do
    echo "   note : $p changed but has no CI-mirrored suite — test it manually if needed"
done

if [ "$DRY_RUN" -eq 1 ]; then
    echo "== dry run — nothing executed"
    exit 0
fi

# --- Lint (pre-commit; same runner preference as scripts/commit.sh) ------------
# Prefer the root Poetry env's pre-commit over one on PATH. The config's
# `language: system` hooks (jupyter-notebook-clear-output) resolve their
# executable from the invoking environment: the root env has jupyter, a
# system pre-commit typically does not — which turns into a phantom
# "Executable `jupyter` not found" lint failure. The env must be probed for
# its OWN bin/pre-commit — `poetry run pre-commit --version` would lie,
# because `poetry run` falls through to the caller's PATH for binaries the
# env lacks. Called lazily, only by the branches that actually lint, so
# suite-only modes still work on machines with no pre-commit anywhere.
select_lint_runner() {
    local root_env="" jupyter_ok=1
    if command -v poetry >/dev/null 2>&1; then
        root_env="$(poetry env info --path 2>/dev/null || true)"
    fi
    if [ -n "$root_env" ] && [ -x "$root_env/bin/pre-commit" ]; then
        PC=(poetry run pre-commit)
        # `poetry run` PATH = env bin + caller PATH, so either may supply jupyter.
        if [ ! -x "$root_env/bin/jupyter" ] && ! command -v jupyter >/dev/null 2>&1; then
            jupyter_ok=0
        fi
    elif command -v pre-commit >/dev/null 2>&1; then
        PC=(pre-commit)
        command -v jupyter >/dev/null 2>&1 || jupyter_ok=0
    else
        echo "check.sh: no pre-commit found (neither the root poetry env nor PATH) — run 'poetry install' at the repo root" >&2
        exit 2
    fi
    # Whichever runner won: if it cannot find jupyter, the notebook-clearing
    # hook dies with "Executable `jupyter` not found" on every .ipynb — a
    # phantom failure unrelated to the change. Skip that one hook loudly
    # instead; CI's pre-commit workflow still enforces it.
    if [ "$jupyter_ok" -eq 0 ]; then
        export SKIP="${SKIP:+$SKIP,}jupyter-notebook-clear-output"
        echo "   note : effective pre-commit cannot find 'jupyter' — skipping jupyter-notebook-clear-output (CI still runs it)"
    fi
}

# The documentation drift audit, the way CI runs it (.github/workflows/
# doc-audit.yml). Always the whole tree, never just the changed files: a
# rename or deletion in one package can orphan a docstring citation in
# another, so it runs whenever anything changed — deletions included.
# Stdlib-only, but Python >= 3.11 (tomllib): prefer the root env's python
# over whatever `python3` is on PATH (macOS ships 3.9). Quiet on success;
# the full report on failure.
root_python() {  # root_python <what> — prints the interpreter, or fails loudly
    local py=python3 root_env=""
    if command -v poetry >/dev/null 2>&1; then
        root_env="$(poetry env info --path 2>/dev/null || true)"
    fi
    if [ -n "$root_env" ] && [ -x "$root_env/bin/python" ]; then
        py="$root_env/bin/python"
    fi
    if ! "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
        echo "check.sh: $1 needs Python >= 3.11 ($py is older) — run 'poetry install' at the repo root (see /env-doctor)" >&2
        return 1
    fi
    echo "$py"
}

run_doc_audit() {
    local py report
    py="$(root_python "the doc audit")" || return 1
    report="$(mktemp)"
    if "$py" scripts/doc_audit.py --strict > "$report"; then
        echo "   doc audit: $(grep -o '^\*\*.*\*\*' "$report" | tr -d '*')"
        rm -f "$report"
        return 0
    fi
    cat "$report"
    rm -f "$report"
    return 1
}

# The quality ratchet (scripts/quality_scoreboard.py --check), the way CI's
# doc-audit workflow runs it: the complexity-baseline stamps and the other
# noqa lines may not exceed scripts/quality_baseline.json. Whole tree,
# stdlib-only, about a second; same Python >= 3.11 pick as the doc audit.
run_quality_ratchet() {
    local py
    py="$(root_python "the quality ratchet")" || return 1
    "$py" scripts/quality_scoreboard.py --check | sed 's/^/   /'
    return "${PIPESTATUS[0]}"
}

# Pyright (basic) over the [tool.pyright] include set — the four leaf
# packages — the way CI's pyright job runs it. From the root env: its
# extraPaths resolve the repo's own packages from this checkout, and the
# root env supplies the third-party stubs (caproto, p4p, pydantic, ...).
run_pyright() {
    local root_env=""
    if command -v poetry >/dev/null 2>&1; then
        root_env="$(poetry env info --path 2>/dev/null || true)"
    fi
    if [ -n "$root_env" ] && [ -x "$root_env/bin/pyright" ]; then
        "$root_env/bin/pyright" --pythonpath "$root_env/bin/python"
    elif command -v pyright >/dev/null 2>&1; then
        pyright
    else
        # Same stance as the jupyter hook: skip loudly, CI's pyright job
        # still enforces it. No root env is common in a fresh worktree.
        echo "   note : no pyright (root env or PATH) — skipping the type check (CI's pyright job still runs it; 'poetry install' at the repo root adds it)"
    fi
}

LINT_OK=1
echo "== lint"
if [ -n "$EXPLICIT_PKGS" ]; then
    echo "   (explicit packages — lint skipped; run --lint or --all for it)"
elif [ "$MODE" = "all" ]; then
    select_lint_runner
    "${PC[@]}" run --all-files || LINT_OK=0
    run_doc_audit || LINT_OK=0
    run_quality_ratchet || LINT_OK=0
    run_pyright || LINT_OK=0
elif [ "${#CHANGED[@]}" -gt 0 ]; then
    # Only lint files that still exist (deletions have nothing to lint).
    lint_files=()
    for f in ${CHANGED[@]+"${CHANGED[@]}"}; do
        if [ -e "$f" ]; then
            lint_files+=("$f")
        fi
    done
    if [ "${#lint_files[@]}" -gt 0 ]; then
        select_lint_runner
        "${PC[@]}" run --files ${lint_files[@]+"${lint_files[@]}"} || LINT_OK=0
    else
        echo "   (nothing to lint)"
    fi
    run_doc_audit || LINT_OK=0
    run_quality_ratchet || LINT_OK=0
    run_pyright || LINT_OK=0
else
    echo "   (nothing to lint)"
fi

if [ "$MODE" = "lint" ]; then
    if [ "$LINT_OK" -eq 1 ]; then
        echo "== OK (lint)"
        exit 0
    fi
    echo "== FAILED (lint)"
    exit 1
fi

# --- Test suites ----------------------------------------------------------------
# Mirrors CI's GeecsBluesky step: the mock-CA layer (every module behind
# importorskip("aioca")) must RUN, not skip — a skip means the env lacks the
# `ca` extra (#866; /env-doctor has the install line). The -m expression
# replaces pyproject's addopts filter, hence the explicit `not hardware`.
# `set -o pipefail` above keeps pytest's exit code through the tee.
run_bluesky_suite() {
    local report
    report="$(mktemp)"
    poetry run pytest tests -m "not integration and not fake_server and not hardware" --tb=short -q -rs | tee "$report" \
        || { rm -f "$report"; return 1; }
    if grep -E "could not import '(aioca|p4p)'" "$report"; then
        rm -f "$report"
        echo "check.sh: GeecsBluesky's mock-CA tests skipped — install the ca extra (see /env-doctor)" >&2
        return 1
    fi
    rm -f "$report"
}

# Mirrors CI's portal, Control Room and scanner steps: their contract tests mount a
# peer service's app from the optional `contract` group and importorskip it
# without the group; that skip fails here too (install: poetry install
# --with dev,contract, plus the portal's --extras "analysis render" and
# `poetry run playwright install chromium` for its real-browser render test).
run_contract_suite() {
    local report
    report="$(mktemp)"
    poetry run pytest tests --tb=short -q -rs | tee "$report" \
        || { rm -f "$report"; return 1; }
    if grep -F "the contract group is not installed" "$report"; then
        rm -f "$report"
        echo "check.sh: $1's contract tests skipped — poetry install --with dev,contract (see /env-doctor)" >&2
        return 1
    fi
    rm -f "$report"
}

run_suite() {
    case "$1" in
        GEECS-DataPortal|GeecsControlRoom|GeecsScanner)
            (cd "$1" && run_contract_suite "$1") ;;
        root-tests)
            # Root tests/ is mostly integration-marked; tolerate pytest's
            # no-tests-collected exit code (5), same as CI.
            poetry run pytest tests -m "not integration and not gui" --tb=short -q || [ $? -eq 5 ] ;;
        GEECS-Analysis|ScanAnalysis|GEECS-Data-Utils|GEECS-Schemas)
            poetry run pytest "$1/tests" -m "not integration and not gui" --tb=short -q ;;
        GeecsScreens)
            pnpm --dir GeecsScreens test ;;
        GeecsBluesky)
            (cd GeecsBluesky && run_bluesky_suite) ;;
        GeecsCAGateway|GeecsPvaGateway|GEECS-Core|GEECS-LogTriage|GEECS-MCP|GeecsLogbook|GeecsWebTheme|GeecsArchiver|GeecsCanopy|GeecsConfigurator|GeecsTroubleshoot|GeecsAnalysisWorker|GeecsLiveAnalysis|GeecsFrameRelay|GEECS-Interlocks)
            (cd "$1" && poetry run pytest tests --tb=short -q) ;;
        *)
            echo "check.sh: no runner for '$1'" >&2; return 1 ;;
    esac
}

FAILED=""
for u in $UNITS; do
    if [ "$u" != "root-tests" ] && [ ! -d "$u" ]; then
        echo "== $u — not present on this branch, skipping"
        continue
    fi
    echo "== $u"
    run_suite "$u" || FAILED="$FAILED $u"
done

# --- Summary --------------------------------------------------------------------
echo ""
if [ "$LINT_OK" -eq 0 ] || [ -n "$FAILED" ]; then
    if [ "$LINT_OK" -eq 0 ]; then
        echo "== FAILED: lint"
    fi
    if [ -n "$FAILED" ]; then
        echo "== FAILED:$FAILED"
    fi
    echo "   (env-shaped failure — wrong python, missing extras, 'Command not found'," \
         "a layer collecting as '1 skipped'? → /env-doctor)"
    exit 1
fi
echo "== OK$( [ -n "$UNITS" ] && echo " —$UNITS" )"
