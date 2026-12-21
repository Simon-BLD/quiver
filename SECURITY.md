# Security policy

Quiver runs locally. Its GUI server listens on the loopback interface only (127.0.0.1), refuses requests from other
origins, and runs flutter jobs in a separate, bounded process tree. Quiver reads input files (JSON, CSV, CalculiX
results, NumPy `.npz` without pickled objects) that may come from other people, so a malformed or hostile input file
is the main risk.

## Reporting a vulnerability

Please report suspected vulnerabilities **privately** through GitHub's private vulnerability reporting
("Security" tab of the repository, "Report a vulnerability"). If that is not available, write to
simon.betlinski@blueleaf-dynamics.com. Do not open a public issue for a vulnerability.

Include the version or commit, the steps to reproduce and the effect. You will receive an acknowledgement as soon as
the maintainer can review the report. Quiver is maintained by one person, so response times are best-effort. There is
no bug bounty.

## Supported versions

Only the latest state of the default branch is supported. No released binaries exist.

## Scope

In scope:
* the GUI server (`tools/gui/`), including exposure beyond the loopback interface and cross-origin access;
* code execution or file access outside the workspace through crafted input files;
* resource exhaustion that escapes the job limits.

Out of scope:
* numerical inaccuracy: report it as a normal issue, with a reproducible case;
* vulnerabilities of third-party packages (report them to their maintainers);
* CalculiX itself.
