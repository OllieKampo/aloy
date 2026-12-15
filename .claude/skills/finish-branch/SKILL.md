---
name: finish-branch
description: Finish a branch before its pull request opens. Update it, run the checks, add the changelog entry, write the description, delete the plan, have it reviewed and handle the findings. Use when the work on a branch is done, or when asked to wrap up, review or write the pull request for a branch.
---

# Finish a branch

1. **Update.** `git fetch origin`, then `git merge origin/main`. Pull
   requests are squash-merged, so a merge commit here costs nothing.

2. **Check.** `just check` must pass. If the public API changed, run
   `just api-update`, read the `API.txt` diff, and add an entry to the
   package's `CHANGELOG.md` under **Unreleased**: one line in the user's
   terms, under Added, Changed, Deprecated, Removed or Fixed. An internal
   change gets no entry.

3. **Mark the records.** Set the milestone goal or roadmap phase the branch
   completes to *Done*.

4. **Describe.** Write the description to `target/pr.md`, from
   `.github/pull_request_template.md`. Its first line is the title,
   `# <type>(<package>): <summary>`. State facts a reviewer can check:
   each acceptance criterion as met or not met with its evidence, the
   commands run and their results, benchmark figures with their baseline.
   Leave out judgements of your own work.

5. **Drop the plan.** `git rm` the plan and commit
   `docs: drop the plan for <branch>`. CI refuses a pull request that still
   has one.

6. **Review.**
   - A branch that had a plan is always reviewed.
   - For a branch without one, ask the developer whether they want a
     review, and give your recommendation. Recommend one when the branch
     changes the public API, touches binding or concurrency code, or is
     more than about a hundred lines. Recommend against for a docs or
     typo fix.

   Start the `reviewer` agent as a fresh sub-agent and tell it only the
   branch's name. If you cannot start a sub-agent, say so and ask how the
   developer wants the branch reviewed. Never review it yourself in the
   same context.

7. **Handle the findings.** They are claims to check, not instructions.
   Check each against the code. Fix those that hold, in new commits, and
   rerun `just check`. Decline the rest, each with a reason. Then rewrite
   `target/pr.md` so it describes the branch as it now stands. Ask for a
   second review only if the fixes changed behaviour substantially, and
   stop after two rounds.

8. **Hand over.** Give the developer the description, and the findings
   fixed and declined. Open the pull request only when they ask:

   ```sh
   git push
   gh pr create --title "<title>" --body-file target/pr.md
   ```

   Leave the title line out of the body.
