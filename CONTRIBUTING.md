# Contributing to Coro

This guide covers the development setup, the checks and the pull request process.
Report a vulnerability through [SECURITY.md](SECURITY.md), never in a public issue.

## Before you start

Search the [open issues](https://github.com/collectiveai-team/coro/issues), then open one
with the template that fits:

- [Bug report](https://github.com/collectiveai-team/coro/issues/new?template=bug_report.md)
- [Feature proposal](https://github.com/collectiveai-team/coro/issues/new?template=feature_proposal.md)

[CONTEXT.md](CONTEXT.md) defines the domain terms, [docs/adr/](docs/adr) records the
architecture decisions, and [CONVENTIONS.md](CONVENTIONS.md) lists the code conventions.

## Set up

You need:

- Git and [uv](https://docs.astral.sh/uv/). The project runs on Python 3.12, which
  `uv python install 3.12` installs.
- `ffmpeg` on your `PATH`. The WebSocket end-to-end tests decode audio with it.
- Docker with Buildx, and Node.js with `npx`, for the hooks in `prek.toml` that use them.

Fork the repository on GitHub if you have no write access, then clone your fork:

```sh
git clone https://github.com/<your-user>/coro
cd coro
uv sync --extra cpu --group bench
uvx prek install --hook-type pre-commit --hook-type commit-msg
```

On a machine with an NVIDIA GPU, use `--extra cuda` in place of `--extra cpu`. The two
extras are mutually exclusive. The `bench` group installs `meeteval`, which the benchmark
tests import.

Pass the same extra to every `uv run`. A bare `uv run` syncs to the default environment and
uninstalls `onnxruntime`.

Start the server with:

```sh
uv run --extra cpu coro
```

## Run the checks

```sh
uv run --extra cpu --group bench pytest    # all tests
uvx prek run --all-files                   # format, lint, types and the other hooks
```

Add a path to run part of the tests:

```sh
uv run --extra cpu --group bench pytest tests/core
```

The tests block network sockets. Tests with the `real_model` marker load model checkpoints
over the network and run only with `CORO_RUN_REAL_MODEL_TESTS=1`.

`prek` reads `prek.toml`, the configuration that CI uses. Some hooks change files: review
the changes, stage them and run the command again.

`.abide/rubric.json` lists the Markdown files of the repository. When you add one, the
`botica (rubric of abide)` hook fails until you regenerate the rubric:

```sh
uv run --extra cpu botica rules export --format abide
```

## Propose a change

1. Create a branch from `main`.
2. Make one change per pull request, with a test for each behaviour that changes. `tests/`
   mirrors the layout of `coro/`.
3. Run the tests and the hooks.
4. Write commit messages as [Conventional Commits](https://www.conventionalcommits.org/),
   for example `fix(asr): keep requests alive when alignment fails`. Leave out
   `Co-authored-by` trailers that name an AI tool: the `no-ai-coauthorship` check rejects them.
5. Push the branch and open a pull request against `main`. Its title follows Conventional
   Commits too.
6. Fill in the [pull request template](.github/pull_request_template.md): summary, related
   issues, evidence and merge danger. Under evidence, list the commands you ran and their
   output, and say what you did not run.

Leave version strings alone. Versions come from the Git tags of the releases.

## Checks on a pull request

These checks are required on `main`:

| Check | What it runs |
| --- | --- |
| `lint, type-check & test` | The `prek` hooks, `pytest` and the lint of the API contracts |
| `openapi breaking-change gate` | A comparison of the OpenAPI document with the one of the base branch |
| `botica` | The lint rules that `botica.toml` selects |
| `judgment rules` | A review of the diff by a model, against `.abide/rubric.json` |
| `zizmor` | Static analysis of the GitHub Actions workflows |
| `no-ai-coauthorship` | The commit messages |
| `validate PR title` | The Conventional Commits format of the title |
| `osv-scanner (new in this PR) / osv-scan` | Known vulnerabilities that the pull request introduces |

The `judgment rules` check needs a repository secret that GitHub withholds from forks, so it
fails on a pull request from a fork. You cannot fix that failure from your side.
