# Security policy

## Supported versions

Security fixes go to the latest minor release series.

| Version | Supported |
| --- | --- |
| 1.10.x | Yes |
| Earlier than 1.10 | No |

The [releases page](https://github.com/collectiveai-team/coro/releases) lists every version.
Upgrade to the latest patch of the supported series before you report a problem, and check
whether it is still there.

## Report a vulnerability

Send the report through GitHub's private form:
[Report a vulnerability](https://github.com/collectiveai-team/coro/security/advisories/new).
You need a GitHub account. The report is visible to you and to the maintainers.

Do not open a public issue, discussion or pull request about the vulnerability.

Include:

- The version of the `coro-asr` package, the Docker image tag or the commit.
- How you installed it: PyPI, Docker or a source checkout.
- The affected endpoint, command or module.
- The configuration that matters: backends, model, CPU or GPU, and `CORO_*` variables.
- The steps or a small script that reproduce the problem.
- What an attacker gains, and what access the attack needs.
- A fix or a workaround, if you know one.

Remove tokens, credentials and personal audio or transcripts from the report.

## What to expect

The maintainers reply in the private report. There is no guaranteed response time and no
fixed deadline for a fix.
