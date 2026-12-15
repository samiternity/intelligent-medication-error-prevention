"""Intelligent Medication Error Prevention core package."""

SEED = 42
SEVERITY_LABELS = ("Minor", "Moderate", "Major")
SEVERITY_TO_IDX = {"Minor": 0, "Moderate": 1, "Major": 2}
SEVERITY_WEIGHTS = (0.25, 0.60, 1.00)
