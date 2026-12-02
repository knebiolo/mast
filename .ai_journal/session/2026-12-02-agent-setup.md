# Agent setup for OpenCode with a local Qwen model (UTC 2026-12-02)

Branch: chore/agent-setup (from fix/tte-state-timing; uncommitted).

## Why
Hand the repository to a biologist who will use OpenCode Desktop with a local 27B model. Nothing loaded the project
rules automatically, and a small-context model needs concrete commands and guardrails.

## Files
- AGENTS.md: commands, repo map, working rules, safety rules, domain facts, known open issues.
- opencode.jsonc: edit needs approval; edits to .h5, tblMaster*.csv, docs/client and .git denied; read-only git and test commands
  allowed; push, reset, clean, rebase, restore and deletions denied.
- .opencode/command/: /test, /review, /journal.
- docs/AGENT_GUIDE.md: setup, a five-minute check, a safe routine, first tasks.
- ARCHITECTURE.md drift fixed (import method, bout filter, time_0/time_1); CHANGELOG.md.

## Validation
- OpenCode 1.19.4 accepts the config; the resolved build-agent rules match the file in order.
- With a stand-in OpenAI-compatible server, the model request carried AGENTS.md in its system prompt
  (about 27k characters in total with OpenCode's own prompt and tool list).
- pytest: 107 passed, 8 skipped, 1 xfailed (client data test skipped without its database).

## Not verified
- OpenCode Desktop itself (config and command loading, permission prompts); only the command line version was available.
- Slash commands: the files follow the documented format, but `opencode run --command` hung in two attempts.
- Behavior of Qwen specifically (tool calling, rule following).
- The `.ignore` idea for hiding clutter from search could not be tested (ripgrep missing), so it was dropped.

## Next
- Colleague runs the five-minute check in docs/AGENT_GUIDE.md.
- Consider untracking editor leftovers (.spyproject, .pylint.d, .ipynb_checkpoints, .virtual_documents) and trimming the root markdown files.
