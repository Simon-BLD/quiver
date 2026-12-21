"""Explicit outcome of one flutter sweep (M17, OI-86; schema ``quiver-flutter-outcome/1``).

The legacy ``flutter.status`` (frozen enum of aerocase-flutter-results/1) only says whether a p-k g = 0 onset was found
by a tracked root. It is NOT a scientific conclusion: a completed computation whose evidence is incomplete must never be
read as "no onset". The outcome is the single interpretation every interface (driver CLI, result files, GUI job panel,
registration, results view, reports) uses. It is derived from the legacy status and the M11.2 driver assessment
(``flutter.assessment``, tools/aerocase/flutterrun.assess_instability) by ``derive``; nothing numerical is recomputed.

Outcomes (``CONCLUSIVE`` marks the three that state something about the investigated sweep):

  onset_found                 the first instability (flutter, or static divergence) lies INSIDE the sweep, after at least
                              one stable resolved record, and no unresolved evidence lies at or below it;
  no_onset_in_resolved_sweep  no instability and no unresolved evidence anywhere in the sweep (nothing is stated beyond
                              the sweep);
  unstable_at_sweep_start     the first investigated speed is already unstable (label-free record), no unresolved evidence
                              at it: already unstable at V0, the onset is not located (below the sweep);
  inconclusive                unresolved tracking / identity / census evidence at or below the first instability (or
                              anywhere, without one); every solve converged: an earlier instability cannot be excluded;
  not_converged               as inconclusive, but at least one required solve did not converge or a work limit stopped
                              the evidence (non-convergence);
  numerical_failure           the analysis raised (aborted_error) or left the tabulated k range during the sweep
                              (aborted_k_range): no stability statement;
  unsupported_configuration   rejected before the analysis (rejected_k_range): the configuration is outside what the
                              verified analysis supports;
  cancelled, incomplete       job-level outcomes (cancelled by the user; timeout / interrupted / process failure): no result
                              file is read for them (``job_outcome``);
  legacy_unassessed           a file written before the M11.2 driver assessment: only the legacy status is known (a legacy
                              onset is a tracked crossing, not the earliest resolved instability): NOT conclusive.

Rules of preregistration Amendment A-6 (docs/m17/preregistration.md): an unknown legacy status is ``inconclusive``
(UNKNOWN_STATUS); ``onset_found`` needs a refined onset strictly above the first grid speed, or an upper-bound record
with a previous stable record, otherwise ``inconclusive`` (ONSET_NOT_BRACKETED); a stored outcome block is used only if
it equals its derivation from the same file, otherwise the derivation is used, made non-conclusive and flagged
STORED_OUTCOME_MISMATCH.

``basis`` says where the outcome comes from: "assessment" (results written since M11.2), "legacy_status" (earlier files
without an assessment, ``assessed: false``), "status" (rejected / aborted) or "job".
"""
from __future__ import annotations

import math

SCHEMA = "quiver-flutter-outcome/1"
CONCLUSIVE = ("onset_found", "no_onset_in_resolved_sweep", "unstable_at_sweep_start")
ALL = CONCLUSIVE + ("inconclusive", "not_converged", "numerical_failure", "unsupported_configuration", "cancelled",
                    "incomplete", "legacy_unassessed")
LEGACY_STATUS = ("flutter_onset_found", "no_onset_in_sweep", "rejected_k_range", "aborted_k_range", "aborted_error")
HEADLINE = {
    "onset_found": "ONSET FOUND",
    "no_onset_in_resolved_sweep": "NO ONSET in the resolved sweep",
    "unstable_at_sweep_start": "ALREADY UNSTABLE AT V0",
    "inconclusive": "INCONCLUSIVE",
    "not_converged": "NOT CONVERGED",
    "numerical_failure": "NUMERICAL FAILURE",
    "unsupported_configuration": "UNSUPPORTED CONFIGURATION",
    "cancelled": "CANCELLED",
    "incomplete": "INCOMPLETE",
    "legacy_unassessed": "NOT ASSESSED (legacy file)",
}
#: reason codes of unresolved evidence that mean a solve did not converge or work ran out (-> not_converged)
NONCONVERGENCE = ("NON_CONVERGED_POINT", "WORK_LIMIT", "CONTINUATION_NOT_CONVERGED")
_JOB = {"cancelled": "cancelled", "aborted_timeout": "incomplete", "interrupted": "incomplete", "failed": "incomplete"}


def reason_code(reason: str) -> str:
    """Reason code of one unresolved-evidence text of flutterrun.assess_instability (stable, documented mapping)."""
    r = reason.lower()
    if r.startswith("oscillatory point not converged"):
        return "NON_CONVERGED_POINT"
    if "work limit" in r:
        return "WORK_LIMIT"
    if r.startswith("density continuation"):
        return "CONTINUATION_NOT_CONVERGED" if "not converged" in r else "CONTINUATION_UNRESOLVED"
    if r.startswith("tracking step unresolved"):
        return "TRACKING_UNRESOLVED"
    if r.startswith("consistent-root census incomplete"):
        return "CENSUS_INCOMPLETE"
    if r.startswith("real-root count"):
        return "STATIC_COUNT_MISMATCH"
    return "OTHER"


def derive(status: str, assessment: dict | None, V_grid: list | tuple | None = None) -> dict:
    """Outcome record of one sweep from its legacy status and its driver assessment (or None for pre-M11.2 files).

    A malformed or self-contradictory assessment never yields a conclusive outcome (Codex review C F6): it is
    'inconclusive' with ASSESSMENT_MALFORMED / ASSESSMENT_CONTRADICTORY.
    """
    try:
        return _derive(status, assessment, V_grid)
    except (TypeError, KeyError, AttributeError, ValueError, IndexError) as e:
        return {"schema": SCHEMA, "status": status, "outcome": "inconclusive", "conclusive": False,
                "basis": "assessment", "assessed": True, "reasons": ["ASSESSMENT_MALFORMED"], "first_instability": None,
                "statement": f"the stored assessment cannot be read ({type(e).__name__}: {e})"[:500]}


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _derive(status: str, assessment: dict | None, V_grid: list | tuple | None = None) -> dict:
    base = {"schema": SCHEMA, "status": status}
    if status == "rejected_k_range":
        return dict(base, outcome="unsupported_configuration", conclusive=False, basis="status", assessed=False,
                    reasons=["REJECTED_K_RANGE"], first_instability=None,
                    statement="rejected before the analysis: the reduced frequency range needed is not tabulated")
    if status in ("aborted_k_range", "aborted_error"):
        return dict(base, outcome="numerical_failure", conclusive=False, basis="status", assessed=False,
                    reasons=[status.upper()], first_instability=None, statement="analysis aborted: no stability statement")
    if status not in LEGACY_STATUS:
        return dict(base, outcome="inconclusive", conclusive=False, basis="status", assessed=False,
                    reasons=["UNKNOWN_STATUS"], first_instability=None, statement=f"unknown legacy status {status!r}")
    if not isinstance(assessment, dict) or not assessment.get("classification"):
        return dict(base, outcome="legacy_unassessed", conclusive=False, basis="legacy_status", assessed=False,
                    reasons=["NOT_ASSESSED"], first_instability=None,
                    statement=f"result written before the M11.2 driver assessment: legacy p-k status {status!r} only (a "
                              "legacy onset is a tracked g = 0 crossing, not the earliest resolved instability; no "
                              "label-free record or unresolved-evidence check is stored in this file)")
    cls = assessment["classification"]
    first = assessment.get("first_instability")
    grid0 = (V_grid or assessment.get("V_grid_m_s") or [None])[0]
    if first is not None and (not isinstance(first, dict) or not _finite(first.get("V_m_s"))):
        raise ValueError("first_instability without a finite V_m_s")
    if grid0 is not None and not _finite(grid0):
        raise ValueError("first grid speed not finite")
    unres = assessment.get("unresolved") or []
    if not isinstance(unres, list):
        raise ValueError("unresolved is not a list")
    if cls == "aborted":
        return dict(base, outcome="numerical_failure", conclusive=False, basis="assessment", assessed=True,
                    reasons=["ABORTED"], first_instability=None, statement=assessment.get("note", ""))
    if cls == "inconclusive":
        codes = assessment.get("reason_codes") or sorted({reason_code(d.get("reason", "")) for d in
                                                          assessment.get("unresolved") or []})
        oc = "not_converged" if any(c in NONCONVERGENCE for c in codes) else "inconclusive"
        return dict(base, outcome=oc, conclusive=False, basis="assessment", assessed=True, reasons=list(codes),
                    first_instability=first, statement=assessment.get("note", ""))
    if cls in ("flutter", "divergence"):
        # unstable at the first speed: an upper-bound record AT it without a previous stable record, or an exact
        # (refined) instability at or below it (e.g. the exact static divergence speed lies below the sweep)
        at_start = first is not None and grid0 is not None and (
            (first.get("upper_bound_only") and first.get("previous_stable_record_V_m_s") is None
             and abs(first["V_m_s"] - grid0) <= 1e-9 * abs(grid0))
            or (not first.get("upper_bound_only") and first["V_m_s"] <= grid0 * (1 + 1e-9)))
        if at_start:
            return dict(base, outcome="unstable_at_sweep_start", conclusive=True, basis="assessment", assessed=True,
                        reasons=[], first_instability=first, kind=cls, statement=assessment.get("note", ""))
        prev = first.get("previous_stable_record_V_m_s") if first is not None else None
        bracketed = first is not None and (
            (not first.get("upper_bound_only") and grid0 is not None and first["V_m_s"] > grid0)
            or (first.get("upper_bound_only") and _finite(prev) and prev < first["V_m_s"]   # review C F6: ordered
                and (grid0 is None or prev >= grid0 * (1 - 1e-9))))
        if not bracketed:
            return dict(base, outcome="inconclusive", conclusive=False, basis="assessment", assessed=True,
                        reasons=["ONSET_NOT_BRACKETED"], first_instability=first, kind=cls,
                        statement=assessment.get("note", ""))
        return dict(base, outcome="onset_found", conclusive=True, basis="assessment", assessed=True, reasons=[],
                    first_instability=first, kind=cls, statement=assessment.get("note", ""))
    if cls == "no_instability_in_sweep":
        if first is not None or unres:                 # review C F6: contradicts "no instability, nothing unresolved"
            return dict(base, outcome="inconclusive", conclusive=False, basis="assessment", assessed=True,
                        reasons=["ASSESSMENT_CONTRADICTORY"], first_instability=first,
                        statement=assessment.get("note", ""))
        return dict(base, outcome="no_onset_in_resolved_sweep", conclusive=True, basis="assessment", assessed=True,
                    reasons=[], first_instability=None, statement=assessment.get("note", ""))
    return dict(base, outcome="inconclusive", conclusive=False, basis="assessment", assessed=True,
                reasons=[f"UNKNOWN_CLASSIFICATION:{cls}"], first_instability=first, statement=assessment.get("note", ""))


def of_meta(meta: dict) -> dict:
    """The outcome of a results file (documented migration): derived from the file's status and assessment; a stored
    block (results written since M17) is returned only if it equals that derivation, otherwise the derivation is used,
    non-conclusive, with STORED_OUTCOME_MISMATCH (Amendment A-6)."""
    fl = meta.get("flutter", {})
    oc = fl.get("outcome")
    grid = (meta.get("flight_condition") or {}).get("V_grid_m_s")
    d = derive(fl.get("status", ""), fl.get("assessment"), grid)
    if "outcome" in fl and oc is None:          # review C F6: a present null is not an absent block
        return dict(d, conclusive=False, reasons=list(d.get("reasons") or []) + ["STORED_OUTCOME_MALFORMED"],
                    stored_outcome=None, derived_on_read=True)
    if isinstance(oc, dict) and oc.get("schema") == SCHEMA:
        if _same(oc, d):
            return oc
        return dict(d, conclusive=False, reasons=list(d.get("reasons") or []) + ["STORED_OUTCOME_MISMATCH"],
                    stored_outcome=oc.get("outcome"), derived_on_read=True)
    if oc is not None:                          # present but not a block of this schema (Codex review B F4)
        return dict(d, conclusive=False, reasons=list(d.get("reasons") or []) + ["STORED_OUTCOME_MALFORMED"],
                    stored_outcome=oc.get("outcome") if isinstance(oc, dict) else None, derived_on_read=True)
    return dict(d, derived_on_read=True)


def _same(a, b) -> bool:
    """Equality of two outcome records as canonical JSON text (floats exact, tuples as lists). Comparing the TEXT keeps
    types apart: true is not 1, false is not 0 (Codex review C F6)."""
    import json
    try:
        return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    except (TypeError, ValueError):
        return False


def job_outcome(state: str) -> dict:
    """Outcome of a job that produced no readable result (cancelled, timeout, interrupted, failed)."""
    oc = _JOB.get(state, "incomplete")
    return {"schema": SCHEMA, "outcome": oc, "conclusive": False, "basis": "job", "assessed": False, "reasons": [state.upper()],
            "first_instability": None, "statement": f"job {state}: no result, not a stability statement"}


def headline(oc: dict) -> str:
    """One-line display of an outcome (used identically by the CLI, the summary, the GUI and the job panel)."""
    h = HEADLINE.get(oc.get("outcome"), str(oc.get("outcome")).upper())
    fi = oc.get("first_instability") or {}
    if oc.get("outcome") in CONCLUSIVE and not oc.get("conclusive"):
        # review B F4: a conclusive CLASS made non-conclusive (contradictory / malformed stored block) never shows a
        # conclusive headline; the derived class is named as such
        return f"NOT CONCLUSIVE [{', '.join(oc.get('reasons') or [])}] (derived from the file: {h})"
    if oc.get("outcome") == "onset_found" and fi:
        h += f": {oc.get('kind', fi.get('kind'))} at {fi['V_m_s']:.6g} m/s" + (" (bracket upper bound)" if fi.get("upper_bound_only") else "")
    elif oc.get("outcome") == "unstable_at_sweep_start" and fi:
        if fi.get("upper_bound_only"):         # review B F5: the wording distinguishes a located threshold below the sweep
            h += f" ({fi.get('kind')} at the first speed {fi['V_m_s']:.6g} m/s; onset not located, below the sweep)"
        else:
            h += f" ({fi.get('kind')} threshold at {fi['V_m_s']:.6g} m/s, at or below the first speed)"
    elif oc.get("outcome") == "legacy_unassessed":
        h += f": legacy status {oc.get('status')}"
    elif oc.get("reasons") and not oc.get("conclusive"):
        h += f" [{', '.join(oc['reasons'])}]"
    return h


def critical_role(meta: dict, oc: dict | None = None) -> str | None:
    """Role of the stored legacy critical point (the first g = 0 crossing of a tracked root), M17 / Codex review C F1-F4.

    None               no stored critical point;
    "assessed_onset"   the outcome is a conclusive onset_found of kind flutter whose refined (not upper-bound) first
                       instability is THIS crossing (same speed): it is the flutter onset of the sweep;
    "legacy"           a file without assessment (legacy_unassessed): shown as before, labelled NOT ASSESSED;
    "not_onset"        anything else (unstable at V0, divergence first, bracketed label-free instability first,
                       inconclusive, contradictory stored block, ...): a tracked crossing, NOT the first instability.
    Every interface presents the crossing according to this role; its numbers are never removed.
    """
    fl = meta.get("flutter") or {}
    c = fl.get("critical")
    if not isinstance(c, dict):
        return None
    oc = oc if oc is not None else of_meta(meta)
    if oc.get("outcome") == "legacy_unassessed":
        return "legacy"
    fi = oc.get("first_instability") or {}
    if (oc.get("outcome") == "onset_found" and oc.get("conclusive") is True and oc.get("kind", fi.get("kind")) == "flutter"
            and fi.get("kind") == "flutter" and not fi.get("upper_bound_only") and _finite(fi.get("V_m_s"))
            and _finite(c.get("V")) and abs(fi["V_m_s"] - c["V"]) <= 1e-9 * max(abs(c["V"]), 1.0)):
        return "assessed_onset"
    return "not_onset"


NOT_ONSET_RELEVANCE = "tracked crossing, NOT the assessed first instability (see the outcome)"
LEGACY_SUFFIX = " [legacy file, NOT ASSESSED]"


def candidate_relevance(rel: str, role: str | None) -> str:
    """Displayed relevance of a stored candidate under the role of the critical point (one rule for every interface)."""
    if not rel.startswith("critical"):
        return rel
    if role == "not_onset":
        return NOT_ONSET_RELEVANCE
    if role == "legacy":
        return rel + LEGACY_SUFFIX
    return rel
