"""The Cut 5 fences, derived on the cohort that reaches Cut 5: per screening duration,
expm1(median(log1p(x)) + CUT5_MAD_K * MAD(log1p(x))) over the leave-one-out influence of every
surviving athlete-year (log scale because the influence is right-skewed and bounded at 0)."""

from __future__ import annotations

import numpy as np


from gcclean.build.config import MAD_K as CUT5_MAD_K  # noqa: E402


def logmad_threshold(values, k=CUT5_MAD_K):
    lx = np.log1p(np.asarray(values, dtype=float))
    med = float(np.median(lx))
    mad = float(np.median(np.abs(lx - med)))
    return float(np.expm1(med + k * mad))
