"""Bootstrap re-runs: each group's matches resampled with replacement, seeded."""

import numpy as np
import pandas as pd

from fpl.pipeline import _resample


def test_resample_keeps_group_sizes_and_is_seeded():
    df = pd.DataFrame({"element": [1] * 6 + [2] * 3, "x": range(9)})
    a = _resample(df, "element", np.random.default_rng(1))
    b = _resample(df, "element", np.random.default_rng(1))
    c = _resample(df, "element", np.random.default_rng(2))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)
    assert a["element"].value_counts().to_dict() == {1: 6, 2: 3}
    assert set(a.loc[a["element"] == 2, "x"]) <= {6, 7, 8}  # never borrows another's rows
