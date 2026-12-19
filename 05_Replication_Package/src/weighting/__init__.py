"""Exploratory weighting diagnostics (`aise weighting`) and enterprise frame counts (`aise sbs-frame`).

The weighting diagnostics were specified after the primary and robustness results were known and are exploratory. They
reuse the primary estimators and the robustness specification machinery unchanged and write results/tables/weighting_*.csv
and results/weighting_outputs_manifest.csv. The frame counts are descriptive (results/tables/sbs_frame_*.csv). Neither
modifies the outputs of earlier stages.
"""
