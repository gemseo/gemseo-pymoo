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
"Test helpers."

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import pytest
from gemseo.optimization.factory import OptimizationLibraryFactory
from gemseo.util.testing.pytest_conftest import *  # noqa: F403

if TYPE_CHECKING:
    from collections.abc import Callable

    from gemseo.algos.optimization_result import OptimizationResult
    from gemseo.optimization import OptimizationProblem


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
