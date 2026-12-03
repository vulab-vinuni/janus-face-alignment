# Image planes of the contact faces (Supplementary Note 9)

`alpha_monolayers_faces.csv`: clamped-ion polarizability and field-induced image planes of the 108 X–A–M–Q monolayers and the 116 monolayers of the transfer test (QE, ±0.051 V/Å sawtooth field with dipole correction).
Columns: `alpha_A3` (α_zz, Å^3), `alpha_per_area_A` (α_zz/A, Å), `zim_top`, `zim_bot` (centroid of the induced density outside the outermost atomic plane, Å), `zX`, `zQ` (the same for the first- and last-named element of the compound), `charge_check` (integrated induced charge, e).
`overlap_model_points.csv`: screening factor per contact class from DFT (`S`, `lo`, `hi`) and from S = 0.66 − 0.21 ov (`Sm`, through-origin estimator over the per-interface predictions), and the ΔE_m²-weighted class overlap `ov` (Å), for which 0.66 − 0.21 ov equals `Sm` (main-text Fig. 4b).
Scripts: `analysis/image_planes/` (inputs, task, analysis) and `figures/fig_overlap.py`.
