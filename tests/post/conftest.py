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
#
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                           documentation
#        :author: Gabriel Max DE MENDONÇA ABRANTES
"""Fixtures for the tests of the pymoo post-processing."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import pytest
from gemseo.doe.factory import DOELibraryFactory
from gemseo.post.factory import PostFactory
from gemseo.problem.multiobjective_optimization.chankong_haimes import ChankongHaimes
from gemseo.problem.multiobjective_optimization.viennet import Viennet
from gemseo.problem.optimization.power_2 import Power2

if TYPE_CHECKING:
    from collections.abc import Callable

    from gemseo.optimization import OptimizationProblem


@pytest.fixture(scope="module")
def evaluate_with_doe() -> Callable[[OptimizationProblem, int], OptimizationProblem]:
    """Return a function filling the database of a problem with a deterministic DOE.

    The DOE is a full factorial design,
    so that the database does not depend on any random number generator,
    nor on the version of an optimizer.

    Returns:
        A function `evaluate(problem, n_samples)` evaluating `problem`
        at the points of a full factorial design of `n_samples` points
        and returning it.
    """
    factory = DOELibraryFactory()
    settings_class = factory.get_settings_class("PYDOE_FULLFACT")

    def evaluate(problem: OptimizationProblem, n_samples: int) -> OptimizationProblem:
        """Evaluate a problem at the points of a full factorial design.

        Args:
            problem: The problem to evaluate.
            n_samples: The total number of points of the full factorial design,
                not the number of levels per dimension;
                when it is not the `d`-th power of an integer,
                where `d` is the dimension of the design space,
                the largest such power below it is used.

        Returns:
            The problem, with its database filled.
        """
        factory.execute(problem, settings_class(n_samples=n_samples))
        return problem

    return evaluate


@pytest.fixture(scope="module")
def evaluated_problem_1obj(evaluate_with_doe) -> OptimizationProblem:
    """Create and evaluate once per module an optimization problem with 1 objective.

    Tests must not use it directly but `problem_1obj`,
    which gives each test its own copy.

    Args:
        evaluate_with_doe: Fixture returning a function evaluating a problem
            with a DOE.

    Returns:
        A `Power2` instance, with inequality constraints only.
    """
    problem = Power2()
    problem.constraints = list(problem.constraints.get_inequality_constraints())
    return evaluate_with_doe(problem, 5**3)


@pytest.fixture(scope="module")
def evaluated_problem_2obj(evaluate_with_doe) -> OptimizationProblem:
    """Create and evaluate once per module an optimization problem with 2 objectives.

    Tests must not use it directly but `problem_2obj`,
    which gives each test its own copy.

    Args:
        evaluate_with_doe: Fixture returning a function evaluating a problem
            with a DOE.

    Returns:
        A `ChankongHaimes` instance.
    """
    return evaluate_with_doe(ChankongHaimes(), 31**2)


@pytest.fixture(scope="module")
def evaluated_problem_3obj(evaluate_with_doe) -> OptimizationProblem:
    """Create and evaluate once per module an optimization problem with 3 objectives.

    Tests must not use it directly but `problem_3obj`,
    which gives each test its own copy.

    Args:
        evaluate_with_doe: Fixture returning a function evaluating a problem
            with a DOE.

    Returns:
        A `Viennet` instance.
    """
    return evaluate_with_doe(Viennet(), 31**2)


@pytest.fixture
def problem_1obj(evaluated_problem_1obj) -> OptimizationProblem:
    """Create an optimization problem with 1 objective ready to be post-processed.

    Args:
        evaluated_problem_1obj: Fixture returning the problem evaluated once per module.

    Returns:
        A deep copy of the evaluated `Power2` problem, database included,
        so that no test shares its state with another.
    """
    return deepcopy(evaluated_problem_1obj)


@pytest.fixture
def problem_2obj(evaluated_problem_2obj) -> OptimizationProblem:
    """Create an optimization problem with 2 objectives ready to be post-processed.

    Args:
        evaluated_problem_2obj: Fixture returning the problem evaluated once per module.

    Returns:
        A deep copy of the evaluated `ChankongHaimes` problem, database included,
        so that no test shares its state with another.
    """
    return deepcopy(evaluated_problem_2obj)


@pytest.fixture
def problem_3obj(evaluated_problem_3obj) -> OptimizationProblem:
    """Create an optimization problem with 3 objectives ready to be post-processed.

    Args:
        evaluated_problem_3obj: Fixture returning the problem evaluated once per module.

    Returns:
        A deep copy of the evaluated `Viennet` problem, database included,
        so that no test shares its state with another.
    """
    return deepcopy(evaluated_problem_3obj)


@pytest.fixture
def post_factory() -> PostFactory:
    """Create a `PostFactory` instance.

    Returns:
        A post-processing factory instance.
    """
    return PostFactory()
