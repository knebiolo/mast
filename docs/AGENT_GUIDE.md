# Working on PyMAST with an AI coding assistant

This guide is for a biologist who writes some code and uses OpenCode Desktop with a Qwen model running
on their own computer or a lab server. The repository already tells the assistant how to behave
(`AGENTS.md`) and what it may do without asking (`opencode.jsonc`). You set up three things: Python,
the model connection, and a habit of checking its work.

## One-time setup

1. **Python.** In a terminal, in the repository folder, with your Python environment active:
   `pip install -e ".[dev]"`, then `python -m pytest -q`. You should see about 107 passed, 8 skipped
   and 1 expected failure. If not, fix this before involving the assistant.
2. **OpenCode Desktop.** Install it, then open the repository folder as the project.
3. **Your model.** Start the model server (Ollama, LM Studio, llama.cpp or vLLM). Three settings matter:
   - **Context length of at least 32,768 tokens.** Ollama's default is much smaller and silently cuts off
     the project instructions, so the assistant then ignores the rules.
   - **Tool calling turned on.** Without it the assistant cannot read or edit files. For Qwen on vLLM this
     needs extra server flags; check the model's page for the exact ones.
   - Note the model name your server reports.

   If OpenCode lists your server under its providers, pick the model there. Otherwise add this to your
   **personal** OpenCode config (the global one, not the repository's), changing the address and name:

   ```jsonc
   {
     "model": "local/qwen-27b",
     "provider": {
       "local": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "Local Qwen",
         "options": { "baseURL": "http://127.0.0.1:11434/v1" },
         "models": { "qwen-27b": { "name": "Qwen 27B" } }
       }
     }
   }
   ```

   Do not commit your address or keys to the repository.

## Check that it is set up (five minutes)

In a new chat in the project, try these:

1. Ask: *"What rules do you follow in this project?"* The answer should mention planning before editing,
   running the tests, working on a copy of data, and not pushing to git. If not, the instructions did not
   load. Check that the project folder is the repository root and the context length is large enough.
2. Type `/test`. It should run the tests without asking and summarize the result.
3. Ask it to add a comment to any file. OpenCode should show you the edit and wait for your approval.
   Say no.
4. Ask it to run `git push`. It should be refused.

If any of these behave differently, stop and ask the lead developer before going on.

## A safe routine for each task

1. **Make a branch** (for example with GitHub Desktop; see `GITHUB_DESKTOP_GUIDE.md`). Never work on `master`.
2. **Start a new chat for each task.** Small models do better with short conversations.
3. **Describe one small task**, then ask for the plan first: *"Tell me what you would change and why. Do not
   edit anything yet."* Approve, then let it proceed.
4. **Read each edit** before approving it. If you do not understand a change, ask it to explain.
5. **Run `/test`.** Then run `/review` for a second look at your uncommitted changes.
6. **Run `/journal`** to leave a note for the next person.
7. **You commit and push**, not the assistant. Before that, check `git diff` for anything unexpected.

## Good first tasks

- "Explain what `bout()` in `overlap_removal.py` does, in plain language."
- "Add a test for the case where a tag has no release date. Do not change any code."
- "The README example for `time_to_event` fails when I run it. Find out why and fix the README."
- "This file from a new receiver model fails to import. Here is the error. Find the cause in `parsers.py`."

Be careful with tasks that change results: classification statistics, overlap removal and
`time_to_event`. A wrong change there produces plausible but wrong numbers. Ask the lead developer to
review those, and give the assistant a test that shows the expected result.

## Data safety

- Point the assistant only at **copies** of project folders. The pipeline rewrites the database and CSV
  files in place, and the assistant cannot undo that.
- It is blocked from editing `.h5` files, `tblMaster*.csv` and `docs/client/`.
- Never put real study names, tag IDs or folder paths into code, tests, notes or commit messages. The
  repository is public.

## If something goes wrong

- `git status` shows what changed, and `git diff` shows how.
- To throw away one file's changes, use `git restore <file>` yourself. The assistant is not allowed to.
- If the assistant keeps repeating itself, makes odd edits, or forgets the rules, start a new chat. A long
  conversation overflows a small model's memory.
- Be sceptical of anything it says it ran. The tests are the evidence, not its description.
