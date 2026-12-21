# Contributing to Quiver

Contributions are welcome through GitHub pull requests: bug reports, documentation, tests, examples and code.
Quiver is engineering software. A change that looks harmless can change a flutter speed, so this guide asks for more
evidence than many projects do. The maintainer (Szymon Betliński) reviews and approves every change to the numerical
engine.

## Before you start

* For anything larger than a small fix, open an issue first and describe the change and how you will verify it.
* Read [`docs/mathematical_formulation.md`](docs/mathematical_formulation.md) for the conventions:
  * SI units;
  * axes x aft, y outboard, z up;
  * e^{iωt} time dependence;
  * unit modal mass;
  * the reduced frequency k = ω b_ref / V.

  A sign or unit error is the most common way to get a plausible but wrong result.

## Changes that affect numerical results

This covers anything in `src/agard_flutter/`, the case driver in `tools/aerocase/`, or the stored inputs of an
example or test. The pull request must state:

1. **What changes numerically**, and why.
2. **Verification evidence**: the test that shows the new behaviour is correct, against an exact solution, an
   independent formulation, a convergence study or a published reference (cite it).
3. **Effect on existing results**: run the public test suite (`python -m pytest`). Report every changed reference
   value, with signed differences. Tests whose reference data are not distributed are skipped in this repository
   (README.md); the maintainer reruns a numerical-engine change against those data before merging and reports the
   outcome in the pull request.
4. **Regression tests** with stated tolerances for the new behaviour.

Rules:
* Never weaken a test, widen a tolerance, add `xfail`/`skip` or change a stored reference value to make a change
  pass, unless the pull request explains why the old expectation was wrong and the maintainer agrees.
* An expected failure stays visible (`xfail(strict=True)` with the reason).
* Do not tune structural, aerodynamic or damping parameters to reproduce a flutter result. Calibration is allowed only
  against structural targets, and must be documented as such.
* A sweep that is inconclusive, not converged or failed must never be reported as stable.
* Agreement with another computation (another DLM code, a cache, a regression value) is verification at most, never
  validation.

## Scientific references and data

* Cite every published value with source, page and table or figure.
* Do not add data, figures or text from publications, books, standards or other software unless their terms allow
  redistribution. State those terms in the pull request. When in doubt, leave it out and cite it instead.
* Third-party material keeps its own licence: add its licence text to `LICENSES/` and an entry to
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* Mark examples as synthetic, verification or validation cases, and never present a synthetic case as validated.

## AI-assisted contributions

AI coding assistants may be used. You remain responsible for the contribution:
* review and understand every line you submit;
* make sure it does not reproduce code or text whose licence does not allow it;
* verify numerical changes as above. A plausible-looking formula is not evidence.

Say in the pull request when a substantial part was generated with AI assistance. Quiver itself was developed with
AI assistance under the maintainer's direction and review.

## Developer Certificate of Origin

Quiver uses the Developer Certificate of Origin 1.1 (https://developercertificate.org/) instead of a contributor
licence agreement. Sign off each commit:

```
git commit -s -m "Short description"
```

This adds `Signed-off-by: Your Name <your email>` and certifies that you have the right to submit the contribution
under the project's licence (Apache-2.0). If you prefer not to publish your e-mail address, use the no-reply address
that GitHub provides. No copyright assignment is required: you keep the copyright of your contribution.

## Practicalities

* Python 3.13, environment from `requirements.lock.txt`; run `python -m pytest` before pushing.
* Keep modules small, with docstrings that state equations, units and sign conventions.
* Do not commit large solver outputs, credentials, machine-specific paths or personal data.
* Repository files are stored byte-exact (`.gitattributes`: `* -text`). Do not convert line endings.
* By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
