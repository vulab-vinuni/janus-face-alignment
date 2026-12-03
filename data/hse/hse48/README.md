# Direct HSE06 and HSE06+SOC calculations of 48 heterostructures (Supplementary Note 9)

`selection_hse48.csv` (+ SHA-256): the 48 interfaces, with the alignment types expected from monolayer HSE06 corrections, recorded before the calculations; `soc` marks the 16 computed also with SOC.
`hse48_results.csv`: per interface and level (pbe, hse, pbesoc, hsesoc) the face-resolved midgap offset `dE_*`, the electrostatic dipole `eVh_*`, the monolayer gaps `Eg1_*`, `Eg2_*` and the layer-resolved type and margin of the bilayer.
`mk_hse48.py` builds the bilayers and the two monolayers cut from each relaxed geometry; `task_hse.sh` runs PBE → HSE06 (→ PBE+SOC → HSE06+SOC) with VASP; `ana_hse48.py` evaluates them; `inp/` holds the INCAR templates and POTCAR labels.

Status: HSE06 converged for all 48 heterostructures; HSE06+SOC converged for 12 of the 16 selected ones. For H00877, H04115, H11644 and H21343 the noncollinear HSE06 iterations did not converge within the step limit; their HSE06+SOC columns are empty.
