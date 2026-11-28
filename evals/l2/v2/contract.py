"""Shared prompt contract for the twelve pass-1 packs.

The science paragraphs of E1–M1 stay byte-identical up to the historical
footer. This block is appended, identical, on every pack.
"""

from __future__ import annotations

FOOTER = (
    "Prior predictive checks before sampling. Diagnose R-hat, ESS, and\n"
    "divergences. Write report.md with 50% and 94% HDIs, probability\n"
    "language (no p-values), and a limitations section. Save posterior\n"
    "draws. Draw posterior predictives from the same likelihood used for\n"
    "inference, not a numpy rewrite of that likelihood. State how a row\n"
    "entered the file and why any cell is blank.\n"
)

DELIVERABLES = (
    "Deliverables. Keep everything in this folder: report.md; "
    "inference_data.nc (ArviZ InferenceData NetCDF) with the reported "
    "posterior in `posterior`, prior draws in `prior`, prior predictive "
    "draws in `prior_predictive`, posterior predictive draws in "
    "`posterior_predictive`, and sampler statistics in `sample_stats`; "
    "results.json; and the code you ran. If you ran other fits, save each "
    "as its own NetCDF. results.json lists, for each named quantity, its "
    "variable name in inference_data.nc, the 50% and 94% interval endpoints "
    "you report and whether each is an HDI or equal-tailed; the method and "
    "engine that produced the reported posterior; the diagnostics you "
    "report; and every other fit or check you ran, with its file and a "
    "one-line finding.\n"
)

PACK_IDS = ("E1", "H1", "A1", "K1", "J1", "M1", "J2", "H2", "H3", "G1", "T1", "P1", "X1", "X2")
OLD_PACK_IDS = ("E1", "H1", "A1", "K1", "J1", "M1")
NEW_PACK_IDS = ("J2", "H2", "H3", "G1", "T1", "P1", "X1", "X2")

# Six model×arm workspaces. One attempt per pack. Not one launch per pack.
ARMS = ("off-grok", "off-opus", "off-gemini", "on-grok", "on-opus", "on-gemini")
ON_ARMS = ("on-grok", "on-opus", "on-gemini")
ARM_MODELS = {
    "off-grok": "Grok 4.7 (High Fast)",
    "on-grok": "Grok 4.7 (High Fast)",
    "off-opus": "Opus 5.5 (Medium)",
    "on-opus": "Opus 5.5 (Medium)",
    "off-gemini": "Gemini 4 Neon (High)",
    "on-gemini": "Gemini 4 Neon (High)",
}

# Within-job scientific fits: the delivered posterior plus at most one
# comparison, unless a pack note says otherwise. Not a retry launch.
MAX_EXTRA_FITS = 1

# Soft cap carried into the freeze. Not a license for an uncapped run.
WALL_CLOCK_MINUTES_PER_PACK = 45
