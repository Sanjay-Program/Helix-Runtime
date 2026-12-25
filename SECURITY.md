# Security Policy

## Supported versions

BDNA is an experimental project. No released version is supported yet. Security
fixes apply to the current `main` branch only.

## Reporting a vulnerability

Do not open a public GitHub issue, discussion, or pull request for a
vulnerability that could be exploited.

Report it privately by opening a GitHub Security Advisory:

1. Go to the repository's **Security** tab.
2. Choose **Report a vulnerability**.
3. Include the affected commit, platform, and compiler.
4. Include a reproduction: the small input file, command, and observed crash
   or memory error.

If GitHub private reporting is not available to you, contact the maintainer
privately through the contact method on the maintainer's GitHub profile and
ask for a secure channel. Do not send credentials, tokens, or private model
files.

## Scope

Relevant areas include:

- Safetensors, BDM1, BDQ8, config JSON, and tokenizer JSON parsers.
- Size arithmetic, offset checks, and allocation limits during model loading.
- Memory safety, undefined behavior, and out-of-bounds access in kernels.
- The Python `ctypes` boundary and lifetime handling.

## Out of scope

- Vulnerabilities in external runtimes, PyTorch, Transformers, or model files
  obtained from third parties.
- Denial of service caused by a caller supplying a deliberately huge model
  without a configured memory limit.
- The absence of a network server, authentication, or multi-tenant isolation:
  BDNA has no serving layer.

## Known security-relevant findings

- A local Git remote configuration in the original development checkout
  contained an embedded access token. It is not part of the source tree. See
  the audit report for the manual cleanup steps. Do not copy credentials into
  commits, scripts, or issue reports.
- The model loaders validate headers, offsets, shapes, finite values, duplicate
  names, and configured memory budgets. There has been no sustained fuzz
  campaign or allocation-failure injection suite. Treat untrusted model files
  with caution.

## Disclosure

Please allow time for a fix before public disclosure. We aim to acknowledge a
report within 7 days. This is a best-effort policy for a single-maintainer
experimental project, not a commercial support contract.
