"""Design diagnostics: model support, precision and minimum detectable effects, computed before estimation.

The design diagnostics never relate the AI exposure to an outcome. Exposure statistics are computed from exposure values alone,
outcome statistics from outcome values alone, and the two are combined only as scalars (for example a predicted standard
error = outcome residual SD / exposure residual root sum of squares). See `support.py` for the formulas.
"""
