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
"""Tests for the Knapsack problem."""

from __future__ import annotations

import logging

import pytest
from gemseo.util.testing.helper import assert_exception
from numpy import arange
from numpy import array
from numpy import ones
from numpy import zeros
from numpy.testing import assert_array_equal
from pymoo.operators.crossover.sbx import SimulatedBinaryCrossover
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling

from gemseo_pymoo.problems.analytical.knapsack import Knapsack
from gemseo_pymoo.problems.analytical.knapsack import MultiObjectiveKnapsack
from gemseo_pymoo.problems.analytical.knapsack import create_random_knapsack_problem

integer_operators = {
    "sampling": IntegerRandomSampling(),
    "crossover": SimulatedBinaryCrossover(repair=RoundingRepair()),
    "mutation": PolynomialMutation(prob=1.0, eta=3.0, repair=RoundingRepair()),
}
integer_options = {"normalize_design_space": False, "stop_crit_n_x": 99}


@pytest.fixture
def knapsack_max_items() -> Knapsack:
    """Create a `Knapsack` optimization problem.

    Returns:
        A Knapsack instance constrained by the number of items.
    """
    values = array([55.0, 10.0, 47.0, 5.0, 4.0, 50.0, 8.0, 61.0, 85.0, 87.0])
    weights = array([95.0, 4.0, 60.0, 32.0, 23.0, 72.0, 80.0, 62.0, 65.0, 46.0])
    knapsack = Knapsack(
        values,
        weights,
        # capacity_weight=269.0,
        capacity_items=5,
        initial_guess=ones(10),
    )
    # knapsack.solution = (array([0, 1, 1, 1, 0, 0, 0, 1, 1, 1]), array([-295.0]))
    knapsack.solution = (array([1, 0, 0, 0, 0, 1, 0, 1, 1, 1]), array([-338.0]))
    return knapsack


@pytest.fixture
def mo_knapsack() -> MultiObjectiveKnapsack:
    """Create a `MultiObjectiveKnapsack` optimization problem.

    Returns:
        A MultiObjectiveKnapsack instance.
    """
    return MultiObjectiveKnapsack(
        array([55.0, 10.0, 47.0, 5.0, 4.0, 50.0, 8.0, 61.0, 85.0, 87.0]),
        array([95.0, 4.0, 60.0, 32.0, 23.0, 72.0, 80.0, 62.0, 65.0, 46.0]),
        capacity_weight=269.0,
        initial_guess=ones(10),
    )


@pytest.mark.parametrize(
    "args",
    [
        [arange(5), arange(4), ones(5)],
        [arange(5), arange(5), ones(5)],
        [arange(5), arange(5), ones(4), True, 100.0],
        [arange(5), arange(5), ones(5), True, 100.0, 5, ones(4)],
    ],
    ids=[
        "weights-values-size-mismatch",
        "no-capacity",
        "items-ub-values-size-mismatch",
        "initial-guess-size-mismatch",
    ],
)
def test_exceptions(args, snapshot):
    """Test the exceptions raised by `Knapsack`.

    Args:
        args: The arguments for the `Knapsack`.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    with assert_exception(ValueError, snapshot):
        Knapsack(*args)


def test_warnings(caplog):
    """Test the warnings raised by `Knapsack`.

    Args:
        caplog: Fixture to access and control log capturing.
    """
    Knapsack(arange(5), arange(5), 2 * ones(5), True, 100.0)
    assert (
        "gemseo_pymoo.problems.analytical.knapsack",
        logging.WARNING,
        "binary option is ignored because the items upper bounds were provided!",
    ) in caplog.record_tuples


@pytest.mark.parametrize(
    "args",
    [[0], [10, 2.0]],
    ids=["no-items", "capacity-level-out-of-range"],
)
def test_problem_creator_exceptions(args, snapshot):
    """Test the exceptions raised by `create_random_knapsack_problem`.

    Args:
        args: The arguments for the `create_random_knapsack_problem`.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    with assert_exception(ValueError, snapshot):
        create_random_knapsack_problem(*args)


@pytest.mark.parametrize(
    ("args", "problem_class", "objective_dimension"),
    [
        ([10, 0.5, True, "multi"], MultiObjectiveKnapsack, 2),
        ([10, 0.5, False, "single"], Knapsack, 1),
    ],
    ids=["multi", "single"],
)
def test_problem_creator(args, problem_class, objective_dimension):
    """Test the `create_random_knapsack_problem` method.

    Args:
        args: The arguments for the `create_random_knapsack_problem`.
        problem_class: The expected class of the problem.
        objective_dimension: The expected dimension of the objective.
    """
    problem = create_random_knapsack_problem(*args)
    # `MultiObjectiveKnapsack` derives from `Knapsack`: compare the exact types.
    assert type(problem) is problem_class
    assert problem.objective.dim == objective_dimension


def test_optimization(knapsack_max_items, execute_algo):
    """Test the knapsack problem with the ``capacity_items`` constraint.

    Args:
        knapsack_max_items: Fixture returning a Knapsack `OptimizationProblem`
            constrained by the number of items.
        execute_algo: Fixture to execute a problem with an algorithm.
    """
    x_opt, f_opt = knapsack_max_items.solution

    options = dict(max_iter=800, max_gen=20, **integer_operators, **integer_options)
    res = execute_algo(knapsack_max_items, "PYMOO_NSGA2", **options)

    assert_array_equal(x_opt, res.x_opt)
    assert_array_equal(f_opt, res.f_opt)


def test_mo_maximize(mo_knapsack, execute_algo):
    """Test the ``maximize objective`` option.

    Args:
        mo_knapsack: Fixture returning a MultiObjectiveKnapsack `OptimizationProblem`.
        execute_algo: Fixture to execute a problem with an algorithm.
    """
    mo_knapsack.minimize_objective = False

    options = dict(max_iter=500, max_gen=20, **integer_operators, **integer_options)
    res = execute_algo(mo_knapsack, "PYMOO_NSGA2", **options)

    # Known solution (one of the anchor points).
    anchor_x = zeros(10)
    anchor_x[4] = 1
    anchor_f = array([4, -1])
    assert anchor_x in res.pareto_front.x_optima
    assert anchor_f in res.pareto_front.f_optima
