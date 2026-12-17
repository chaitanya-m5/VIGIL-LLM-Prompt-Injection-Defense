"""Threat intelligence: local attack taxonomy and event aggregation (VIGIL).

This is *local* intelligence derived from VIGIL's own detections. It is not a
global or real-time external threat feed (see docs/LIMITATIONS.md).
"""
from vigil.threat_intel.taxonomy import (  # noqa: F401
    CATEGORIES,
    ThreatCategory,
    classify,
    severity_for,
)
from vigil.threat_intel.intel import ThreatIntelligence, ThreatRecord  # noqa: F401
