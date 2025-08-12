
analyze_higgs_gamgam.py - README

Files created:
 - analyze_higgs_gamgam.py : main analysis script

How to use:
 1. Install Python 3.9+ and create a virtualenv (recommended).
 2. pip install uproot awkward numpy matplotlib scipy vector cernopendata-client
 3. Download record 93922 files (or put ROOT files in ./data/GamGam_beta):
    cernopendata-client download-files --record 93922 --outdir ./data/GamGam_beta
 4. Run:
    python /mnt/data/analyze_higgs_gamgam.py --indir ./data/GamGam_beta --outdir ./results --max-files 50

Outputs:
 - results/diphoton_mass_hist.png : histogram + fit
 - printed JSON-like results in console

Notes:
 - If branch names differ, modify branches list in the script.
 - The fit and significance are illustrative; for robust results include full background modelling and uncertainties.
