import numpy as np

from ximpact.metric import (
    ximpact_components,
    ximpact_outcome,
    ximpact_points,
)


def test_ximpact_equations():
    offensive = np.array([0.10])
    defensive = np.array([0.04])
    leverage_score = np.array([0.50])
    leverage_concede = np.array([-0.30])

    score, concede = ximpact_components(
        offensive,
        defensive,
        leverage_score,
        leverage_concede,
    )

    np.testing.assert_allclose(score, [0.05])
    np.testing.assert_allclose(concede, [-0.012])

    impact = ximpact_outcome(
        offensive,
        defensive,
        leverage_score,
        leverage_concede,
    )
    np.testing.assert_allclose(impact, [0.062])


def test_expected_points():
    np.testing.assert_allclose(
        ximpact_points(np.array([0.10]), np.array([0.04])),
        [0.34],
    )
