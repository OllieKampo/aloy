# Contributing

Thank you for looking. Aloy stays small on purpose, so the most useful
first step is usually an issue, not a pull request.

- **Found a bug?** Open a
  [bug report](https://github.com/OllieKampo/aloy/issues/new?template=bug.yml)
  with the smallest example that shows it.
- **Want something added?** Open a
  [proposal](https://github.com/OllieKampo/aloy/issues/new?template=proposal.yml).
  It asks the four questions every addition must answer, which
  [`docs/design.md`](docs/design.md#what-gets-in) explains.

## Making a change

1. Install [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/) and
   [just](https://just.systems), then run `just setup`.
2. Branch from `main` as `<type>/<short-name>`, such as `fix/bimap-inverse`.
3. Make the change, with a test. [`AGENTS.md`](AGENTS.md) lists the rules
   the code follows; they are the same for people and for AI agents.
4. Run `just check`. CI runs the same checks.
5. Open a pull request titled `<type>(<package>): <summary>`, such as
   `fix(structures): return the root from DisjointSet.union`. Pull
   requests are squash-merged, so the title becomes the commit.

If your change alters a package's public API, run `just api-update` and add
a line to that package's `CHANGELOG.md` under **Unreleased**.

Using an AI agent? The repository is set up for it: the agent reads
`AGENTS.md`, and the procedures it needs are short files in
`.claude/skills/`.
