# Writing a Skill

This page is for contributors who want to add a new skill to the repository. Read the [Skills Overview](overview.md) first if you haven't — it covers what a skill is and why the pattern exists.

Not every skill needs this treatment: instruction-only skills like `/land` and `/get-started` are a codified procedure with no wrapped tool, and `/check` and `/lab-status` wrap shell scripts rather than Python packages. This page describes the full two-layer pattern for skills that do deterministic data work; take from it what your skill actually needs.

## The two-layer pattern

A CLI-backed skill has exactly two parts:

**A Python CLI tool** that does the deterministic work. It accepts well-typed arguments, produces structured output (text to read, JSON on request), and has no dependency on any agent or LLM. It can be run by a human, a script, or a CI job. It can be tested with pytest against fixtures. It has a version and a changelog.

**A markdown skill file** at `.claude/skills/<name>/SKILL.md` that wraps invocation of the CLI and describes to the agent how to interpret and act on the output. The markdown file is the UX layer for agentic use; it opens with YAML frontmatter (the skill's `name` and a `description` of when to use it — this is what triggers the skill even when the user doesn't type the slash command), then documents the argument forms, the expected output shape, and what the agent should do at each stage.

The separation matters for the same reason the scanner engine's typed event stream matters: the CLI is the stable contract. The agent is a consumer of that contract, not part of its implementation. When you upgrade the LLM, the CLI doesn't change. When you want to run the CLI in a notebook, you don't need the agent. When you want to test the skill end-to-end, you test the CLI against real or synthetic inputs and separately test that the command file's instructions produce sensible agent behavior on known CLI output.

## How /scan-issue is built

**The CLI** is `geecs-scan-report` (`GEECS-Data-Utils/geecs_data_utils/scan_report.py`): it reads one scan's folder into a `ScanReport` Pydantic model and prints it as text, or as JSON with `--json`. It says what was recorded and never why, so its tests need only made-up folders.

**The skill file** is `.claude/skills/scan-issue/SKILL.md`: how to run the report, how to read it for each kind of trouble, where to look when it is not enough, and what to ask before (filing an issue). It holds no Python and no paths of one site.

## Adding a new skill

**Step 1: the CLI**, in the package that owns the data it reads; a new package only when none does. It should:

- take well-typed arguments, and exit non-zero on failure;
- print text a person can read, and JSON from a Pydantic model on request;
- have tests on synthetic fixtures, with no network.

**Step 2: the skill file**, `.claude/skills/<name>/SKILL.md`:

- YAML frontmatter with the `name` and a `description` that says when to use it, in the words people use;
- the command's common forms, and what it needs (a mounted share, the lab network);
- what each part of the output means and what to do about it;
- what to show the person, and what to ask before doing (filing issues, moving files);
- what the agent cannot do reliably, such as naming a bug without reading the code.

**Step 3: a row** in [Skills Overview](overview.md).

Before adding a skill, see whether one of these covers it with another paragraph: two skills for one question leave the agent to choose.
