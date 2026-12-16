"""vulndetect — shared infrastructure for LLM vulnerability-detection studies.

Studies built on this scaffolding:
  A) Calibrated confidence (conformal prediction over LLM detectors)
  C) Contamination audit (reasoning vs memorized-CVE recall)

This package provides the shared spine: a unified model-calling layer, an
aggressive response cache, a canonical data schema + PrimeVul loader, a
detection runner, and detection metrics.
"""

__version__ = "0.1.0"
