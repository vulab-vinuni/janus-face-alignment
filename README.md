# Contact-face-resolved band alignment in Janus van der Waals heterostructures

Data, models and scripts for the manuscript

> K. A. Vuong, H. T. T. Nguyen, N. Q. Tran, T. D. Nguyen, V. K. Dien, M. C. Vu, *The contact face shapes band alignment and its predictability in Janus van der Waals heterostructures* (submitted to *Nature Communications*).

The study covers 108 Janus X–A–M–Q monolayers (X = S, Se, Te; A = Al, Ga, In; M = Si, Ge, Sn, Pb; Q = P, As, Sb). It includes 832 explicit DFT heterostructure calculations, a contact-resolved linear-response model of the interface dipole with a machine-learned correction, a blind test whose predictions were frozen before the DFT calculations, and a confidence-resolved alignment map of 7 796 lattice-matched interfaces.

## Versions

Each manuscript version refers to a fixed release of this repository; the `main` branch holds the latest state.

| Release | Manuscript version | What it adds |
|---|---|---|
| [`v1.0-draft`](https://github.com/vulab-vinuni/janus-face-alignment/releases/tag/v1.0-draft) | Earlier draft (before the *Nature Communications* revision; Supplementary Notes 1–4) | 108 monolayers, 832 heterostructures, models, blind test, alignment map, MACE phonons and MD |
| [`v2.0-NC-submission`](https://github.com/vulab-vinuni/janus-face-alignment/releases/tag/v2.0-NC-submission) | *Nature Communications* submission (Supplementary Notes 1–8, Supplementary Data 1–2) | Interlayer-distance scan (Note 5), SOC robustness of confident predictions, supercell convergence, pre-registered transfer test on three further Janus families (Note 7), HSE06 monolayer corrections (Note 8), database of 1 328 Janus monolayers |
| [`v2.1-NC-submission`](https://github.com/vulab-vinuni/janus-face-alignment/releases/tag/v2.1-NC-submission) | Revised *Nature Communications* submission (Supplementary Notes 1–9, Supplementary Data 1–2; Figs. 1–6) | Image planes of the contact faces and the face-overlap model of the screening factor (Fig. 4, Supplementary Note 9), direct HSE06 calculations of 48 heterostructures (HSE06+SOC for 12), second pre-registered blind test (40 interfaces), redrawn figures |

Releases only add files; nothing described in an earlier version has been removed or changed. Supplementary figure and table numbers differ between the two manuscript versions because the Supplementary Information was reorganized for the submission.


## Note on Pb-containing structures

The Pb atoms were described with the fully relativistic SG15 pseudopotential, which Quantum ESPRESSO j-averages in calculations without spin–orbit coupling. In this scalar limit the potential overbinds Pb (In–Pb in SeInPbP: 2.821 Å, against 2.932 Å with the scalar-relativistic SG15, 2.929 Å with PseudoDojo and 2.930 Å with VASP PAW), so the Pb monolayers are compressed by 1.4–1.8 % (19 compounds recomputed with SOC; the other eight are expected to behave alike) and their scalar PBE gaps are too large by about 0.26 eV. The same applies to the Pb-containing compounds of the 1 328-monolayer database. Pb-containing interfaces and monolayers are flagged with a `contains_Pb` column in `data/heterostructures/het599_training_set.csv`, `data/predictions/alignment_map7796.csv`, `data/predictions/interfaces7796_descriptors.csv` and `data/janus1328/Supplementary_Data_2_Janus1328.csv`. Because the lattice-matching criterion (≤ 3 %) was evaluated with these lattice constants, the set of matched Pb-containing interfaces and the strain on Pb layers are shifted accordingly. All main conclusions hold without the Pb-containing interfaces (Supplementary Note 10 of the paper).

## Contents

| Path | Description |
|---|---|
| `data/monolayers/monolayers_strain_grid.csv` | 108 monolayers × 9 biaxial strains (−2 … +2 %): lattice constant, total energy, band edges, vacuum levels on the X and Q sides, face-resolved IP/EA, vacuum-level step `dEvac`, DOS effective masses |
| `data/monolayers/formation_energy.csv` | Formation energy per atom relative to the elemental ground states (PBE+D3(BJ)) and PBE gap |
| `data/heterostructures/het832_dft.csv` | All 832 DFT heterostructures: monolayer descriptors at the common lattice constant, stacking, layer-resolved band edges (`VBM1`, `CBM1`, `VBM2`, `CBM2`), vacuum step across the bilayer `dPhi_bi`, band-edge layer weight `w_min`, binding energy `Eb_meV_A2`, interface dipoles `eVh_A` (band-resolved) and `eVh_B` (electrostatic), DFT alignment type |
| `data/heterostructures/het832_relaxed.extxyz` | Relaxed geometries of the 832 heterostructures in their lowest-energy stacking (PBE+D3(BJ), fixed in-plane cell, c = 35 Å); `info` holds id, stack, layers, faces and contact type |
| `data/heterostructures/het_all_stackings_relaxed.extxyz` | All 1 099 relaxed configurations (not independent interfaces): the 832 lowest-energy stackings, 200 additional stackings of the 40-interface pilot set and 67 configurations of the blind set (`lowest_stack`, `in_dft832` flags). The 59 blind interfaces share no material pair with the 832 |
| `data/heterostructures/het599_training_set.csv` | The 599 gapped heterostructures used for fitting, with out-of-fold predictions of each model |
| `data/predictions/interfaces7796_descriptors.csv` | Monolayer descriptors of all 7 796 lattice-matched face-resolved interfaces |
| `data/predictions/alignment_map7796.csv` | Predicted dipole, alignment type, band offsets, localization probability `p_local`, SBO class and confidence regime |
| `data/blind_test/blind60_predictions_FROZEN.csv` | Blind-test predictions recorded **before** the DFT calculations (not modified afterwards) |
| `data/blind_test/blind_eval.csv` | DFT results of the 59 completed blind interfaces and their evaluation |
| `data/phonons/` | Phonon summary (`phon108_summary.csv`; `status_raw` is the automatic label before reassigning near-Γ pockets with mixed polarisation) and dispersions (`bands/*.npz`, Γ–M–K–Γ) of the 108 monolayers from `xamq_F2.model` |
| `models/mace/` | Fine-tuned MACE potential used in the paper (`xamq_F2.model`; two-stage fine-tuning from MACE-MP-0 medium via `xamq_F.model`) and its data set (`train_F.xyz`, 9 453; `valid_F.xyz`, 1 093 configurations; extended XYZ with `REF_energy`, `REF_forces`, `REF_stress` from QE PBE). All configurations of 15 compounds, including SeInPbP and TeAlSnSb, are excluded. `archive_B330/` holds an earlier model for reference |
| `data/monolayers/monolayers108_relaxed.extxyz` | Relaxed unit cells of the 108 monolayers (PBE+D3(BJ), QE) |
| `data/md300K/md300K_summary.csv` | NVT MD at 300 K (fine-tuned MACE, 6×6 supercells, 5 ps): mean temperature, energy fluctuation and drift, mean-square and maximum out-of-plane displacement, broken bonds for all 108 monolayers |
| `data/distance_scan/` | Rigid interlayer-distance scan of seven interfaces (Supplementary Note 4): input points and screening factor along the scan |
| `data/transfer_test/` | Pre-registered transfer test (Supplementary Note 8): frozen selection and registration file (recorded before any DFT), MACE stacking scan, DFT-relaxed geometries, monolayer strain data, per-interface results and screening factors by family and contact |
| `data/hse/` | HSE06 monolayer corrections (VASP; Supplementary Note 7): inputs, job script, face-resolved PBE/HSE06 band edges of the 108 monolayers and the propagation summary |
| `data/hse/het6_check/` | Direct HSE06 calculations on six heterostructures and HSE06+SOC on three of them (VASP; Supplementary Note 7): inputs, job script and `het6_results.txt` |
| `data/hse/soc6_check/` | Direct HSE06+SOC on six monolayers compared with the additive HSE06 + SOC treatment (Supplementary Note 7) |
| `data/monolayers/soc_gap_reduction.csv` | Gap reduction by spin–orbit coupling for the 108 monolayers (QE, PBE vs PBE+SOC) |
| `data/selection/` | Interface lists of the pilot set and the two expansion batches of the DFT heterostructure set |
| `data/janus1328/` | Database of 1 328 Janus monolayers in five families used for the transfer test: properties (Supplementary Data 2) and relaxed structures |
| `data/blind_test_round2/` | Second blind round (Supplementary Note 9): frozen predictions and registration file (SHA-256, recorded before any DFT), MACE-MP-0 stacking scan (`bl2_mace.csv`), selection script and DFT evaluation of the 40 interfaces (`blind2_eval.csv`) |
| `data/image_planes/` | Field-induced image planes of the X and Q faces of the 108 monolayers and the 116 transfer-test monolayers, and the points of the face-overlap model (Fig. 4, Supplementary Note 9) |
| `data/hse/hse48/` | Direct HSE06 (48) and HSE06+SOC (12) calculations of heterostructures with the two monolayers cut from each geometry (VASP; Supplementary Note 9): frozen selection and its SHA-256, inputs, job script, analysis and `hse48_results.csv` |
| `data/phonons/supercell_convergence.csv` | Lowest near-Γ frequency in 6×6, 8×8 and 10×10 supercells for ten compounds |
| `models/model_frozen.json` | Frozen parameters of the contact-resolved model (S_XX, S_XQ, S_QQ, d_int) and classifier thresholds used in the blind test |
| `workflow/qe/` | Quantum ESPRESSO workflow: monolayer strain grid, effective masses, bilayer relaxation and post-processing (layer projection, electrostatic potential), result assembly |
| `analysis/` | Linear-response models, ML residual, localization and SBO classifiers, blind-test selection and evaluation, alignment-map prediction, MACE phonon and MD scripts; `robustness_stats.py` and `soc_confident.py` (Supplementary Notes 1–3 and 7), `distance_scan/`, `transfer_test/`, `hse/` |
| `figures/` | Scripts that generate the figures. Main text: Fig. 1 `fig_workflow.py`; Fig. 2 `fig2_merged.py`; Fig. 3 `fig3_raw.py`; Fig. 4 `fig_overlap.py`; Fig. 5 `fig_merge.py`; Fig. 6 `analysis/transfer_test/fig_gen.py`. Supplementary: Fig. 1 `figS1_all.py`; Fig. 2 `figS_mono_summary.py`; Fig. 3 `fig2_merged.py`; Fig. 4 `fig3_raw.py`; Fig. 5 `analysis/distance_scan/fig_a1.py`; Fig. 6 `fig_merge.py`; Fig. 7 `figS_qq.py`; Fig. 8 `figS_models.py`; Fig. 9 `figS_dataflow.py`; Fig. 10 `analysis/hse/fig_hse.py`; Figs. 11–12 `analysis/transfer_test/figS_gen.py`, `figS_db.py`. Run with `PYTHONPATH=analysis/nature_style NATURE_PT=10.5` (8.5 for the schematics of Fig. 1 and Supplementary Fig. 9, 11 for Fig. 4) to reproduce the published text size |

Notation: `f1`, `f2` are the faces in contact (X = chalcogen, Q = pnictogen); `contact` ∈ {XX, XQ, QQ}; energies in eV, lengths in Å.

## Requirements

Python ≥ 3.10 with numpy, pandas, scipy, scikit-learn and matplotlib; ASE, phonopy and MACE for the phonon scripts; Quantum ESPRESSO ≥ 7.2 for the workflow. Cluster paths, project accounts and executables in the shell scripts are given as `$WORK`, `$SCRATCH`, `$HOME`, `$VASP_BIN` and `<your_project>` and must be adapted.

## Quick start

```bash
pip install numpy pandas scipy scikit-learn matplotlib
python analysis/predict_all.py      # alignment map from the frozen model
python analysis/eval_blind.py data/blind_test/blind60_predictions_FROZEN.csv data/blind_test/blind_eval.csv
```

## Licence

Code: MIT licence (`LICENSE`). Data: Creative Commons Attribution 4.0 (CC BY 4.0). The same terms apply to the Zenodo archive.

## Citation

Please cite the article above (details will be added on publication).

## Contact

Minh Canh Vu (corresponding author) — canh.vm@vinuni.edu.vn; Khiet An Vuong — an.kv@vinuni.edu.vn
HE³ Lab, Center for Materials Innovation and Technology (CMIT), VinUniversity, Hanoi, Vietnam
