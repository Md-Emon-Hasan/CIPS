"""Shared pytest configuration.

Several modules (``utils.eda``, ``preprocessing.visualize_total_runs_distribution``)
build matplotlib figures. On a desktop matplotlib defaults to the interactive
TkAgg backend, so those tests open real Tk windows; running the whole suite in one
session then exhausts Tk and fails intermittently with ``_tkinter.TclError``.
Forcing the non-interactive Agg backend before any test imports pyplot keeps the
suite headless and deterministic, matching how it already runs in CI's container.
"""

import matplotlib

matplotlib.use("Agg", force=True)
