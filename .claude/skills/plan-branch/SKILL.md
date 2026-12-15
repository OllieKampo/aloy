---
name: plan-branch
description: Write a branch's plan with the developer before any code is written, then stop for their agreement. Use when starting work on a milestone goal or roadmap phase, when work needs more than one commit or may outlast a session, or when asked to plan a branch or a task.
---

# Plan a branch

A plan is a contract short enough for the developer to read whole: at most
300 words. It lets any later session resume from the repository alone.

1. **Find the work.** Run `just status`. Read the open milestone's goal,
   its roadmap phase if it has one, the code the work touches, and
   `planning/decisions.md` for anything already settled.

2. **Start the branch** from an up-to-date `main`:

   ```sh
   git fetch origin
   git switch -c <type>/<short-name> --no-track origin/main
   ```

3. **Draft the plan.** Copy `planning/plans/TEMPLATE.md` to
   `planning/plans/<branch>.md`, slashes included, and fill it in.
   - **Objective:** what the branch adds and why, in two or three
     sentences. Link the goal; do not repeat it.
   - **Scope:** what is in, and what a reader might expect that is out.
   - **Acceptance criteria:** numbered, each something a reviewer can
     check: a behaviour, a command's result, a benchmark figure against a
     named baseline. For a new item, include the four admission tests of
     `docs/design.md`.
   - **Commit points:** one box per planned commit, each with its
     Conventional Commits subject, each passing `just check` on its own,
     each small enough for one session.
   - **Next step:** what the next session does first.

4. **Commit and push** the plan as the branch's first commit,
   `docs: plan <summary>`, with `git push -u origin <branch>`. The push
   shows others the work is taken.

5. **Refine it with the developer.** Show them the plan. Ask about anything
   the goal leaves open, and change the plan as they answer.

6. **Stop.** Write no code until they agree. When they do, set
   **Status** to `Agreed <date>` and commit
   `docs: agree the plan for <branch>`.

## While the work runs

- Each commit point's commit ticks its own box and rewrites **Next step**.
- When the work turns out differently, change the commit points and say so
  in your report.
- A change to the objective, the scope or a criterion needs the developer's
  agreement again.
- The plan never reaches `main`: the `finish-branch` skill moves its content
  to the pull request's description and deletes the file.
