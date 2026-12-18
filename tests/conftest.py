# Copyright 2022 Airbus SAS
# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
"""Test helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import pytest
from gemseo.optimization.factory import OptimizationLibraryFactory
from gemseo.util.testing.pytest_conftest import *  # noqa: F403
from pymoo.operators.crossover.sbx import SimulatedBinaryCrossover
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling

if TYPE_CHECKING:
    from collections.abc import Callable

    from gemseo.optimization import OptimizationProblem
    from gemseo.optimization.result import OptimizationResult
    from gemseo.util.typing import RealArray


@pytest.fixture
def execute_algo() -> Callable[..., OptimizationResult]:
    """Return a function executing an optimization problem with a named algorithm.

    Returns:
        A function ``execute_algo(problem, algo_name, **settings)`` that builds the
        settings of the algorithm from ``settings`` and returns the result.
    """
    factory = OptimizationLibraryFactory()

    def execute(
        problem: OptimizationProblem, algo_name: str, **settings: Any
    ) -> OptimizationResult:
        settings_ = factory.get_settings_class(algo_name)(**settings)
        return factory.execute(problem, settings_)

    return execute


@pytest.fixture
def assert_pareto_front() -> Callable[..., None]:
    """Return a function comparing a Pareto front with the exact one.

    The points are compared with exact equality,
    so this helper only suits integer-valued Pareto fronts.

    Returns:
        A function `assert_pareto_front(f_optima, exact_f_optima, complete=True)`
        checking that the Pareto front found is not empty,
        that every point found is in the exact Pareto front
        and, if `complete`, that every point of the exact Pareto front is found.
    """

    def assert_pareto_front_(
        f_optima: RealArray, exact_f_optima: RealArray, complete: bool = True
    ) -> None:
        """Check a Pareto front against the exact one.

        The points are compared with exact equality,
        so this helper only suits integer-valued Pareto fronts.

        Args:
            f_optima: The objective values of the Pareto front found,
                shaped as `(n_points, n_objectives)`.
            exact_f_optima: The objective values of the exact Pareto front,
                shaped as `(n_exact_points, n_objectives)`.
            complete: Whether to check also
                that every point of the exact Pareto front is found.
        """
        assert len(f_optima) > 0, "The Pareto front found is empty."
        is_equal = (f_optima[:, None, :] == exact_f_optima[None, :, :]).all(axis=2)
        is_exact = is_equal.any(axis=1)
        assert is_exact.all(), f"Not in the exact Pareto front: {f_optima[~is_exact]}"
        if complete:
            is_found = is_equal.any(axis=0)
            assert is_found.all(), (
                f"Not in the Pareto front found: {exact_f_optima[~is_found]}"
            )

    return assert_pareto_front_


@pytest.fixture
def integer_settings() -> dict[str, Any]:
    """Return the settings of an algorithm solving a problem with integer variables.

    The pymoo operators are created for each test.

    Returns:
        The settings dictionary, to be copied and completed by the test.
    """
    return {
        "sampling": IntegerRandomSampling(),
        "crossover": SimulatedBinaryCrossover(repair=RoundingRepair()),
        "mutation": PolynomialMutation(prob=1.0, eta=3.0, repair=RoundingRepair()),
        "normalize_design_space": False,
        "stop_crit_n_x": 99,
    }
