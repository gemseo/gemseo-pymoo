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
#                 François Gallard
#                 Lluis ARMENGOL GARCIA
#                 Luca SARTORI
"""Tests for the Pymoo library wrapper."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from gemseo.core.function.array_function import ArrayFunction
from gemseo.enum import VariableType
from gemseo.optimization.factory import OptimizationLibraryFactory
from gemseo.optimization.multiobjective_result import MultiObjectiveOptimizationResult
from gemseo.problem.multiobjective_optimization.chankong_haimes import ChankongHaimes
from gemseo.problem.multiobjective_optimization.multi_objective_knapsack import (
    MultiObjectiveKnapsack,
)
from gemseo.problem.multiobjective_optimization.viennet import Viennet
from gemseo.problem.optimization.power_2 import Power2
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy import ones
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pydantic import ValidationError
from pymoo.operators.mutation.pm import PolynomialMutation

if TYPE_CHECKING:
    from gemseo.optimization import OptimizationProblem
    from gemseo.optimization.result import OptimizationResult
    from gemseo.util.typing import NumberArray

tolerances = {"ftol_rel": 0.0, "ftol_abs": 0.0, "xtol_rel": 0.0, "xtol_abs": 0.0}


class DummyMutation:
    """Dummy mutation operator."""


def _assert_solution(res: OptimizationResult, x_opt: NumberArray, f_opt: float) -> None:
    """Assert that the design variables and the objective are the expected ones.

    Args:
        res: The optimization result.
        x_opt: The expected design variables values at the optimum point.
        f_opt: The expected objective value at the optimum point.
    """
    assert_allclose(res.x_opt, x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)


@pytest.fixture
def pow2_ineq() -> OptimizationProblem:
    """Create a `Power2` problem with only the inequality constraints.

    Returns:
        A `Power2` instance.
    """
    power2 = Power2()
    power2.constraints = list(power2.constraints.get_inequality_constraints())

    x_opt = array([0.5 ** (1.0 / 3.0), 0.5 ** (1.0 / 3.0), 0.0])
    f_opt = Power2().pow2(x_opt)
    power2.solution = (x_opt, f_opt)

    return power2


@pytest.fixture
def pow2_unconstrained() -> OptimizationProblem:
    """Create an unconstrained `Power2` problem.

    Returns:
        A `Power2` instance.
    """
    power2 = Power2()
    power2.constraints = []

    x_opt = array([0.0, 0.0, 0.0])
    f_opt = Power2().pow2(x_opt)
    power2.solution = (x_opt, f_opt)

    return power2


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
        capacity_items=10,
    )


@pytest.mark.parametrize(
    ("algo_name", "field_name", "invalid_value", "error_type"),
    [
        ("PYMOO_NSGA2", "pop_size", "Foo", "int_parsing"),
        ("PYMOO_NSGA3", "ref_dirs_name", 1, "enum"),
        ("PYMOO_UNSGA3", "ref_dirs_name", 1, "enum"),
        ("PYMOO_RNSGA3", "ref_points", "Foo", "is_instance_of"),
        ("PYMOO_GA", "max_gen", "Foo", "int_parsing"),
        ("PYMOO_GA", "max_gen", 0, "greater_than"),
        ("PYMOO_NSGA2", "mutation", DummyMutation(), "is_instance_of"),
    ],
    ids=[
        "nsga2-pop-size",
        "nsga3-ref-dirs-name",
        "unsga3-ref-dirs-name",
        "rnsga3-ref-points",
        "ga-max-gen",
        "ga-max-gen-not-positive",
        "nsga2-mutation",
    ],
)
def test_operators_settings(algo_name, field_name, invalid_value, error_type):
    """Test that an invalid setting value is rejected by the settings model.

    Only the invalid field must be reported by the validation error,
    with the expected error type.

    Args:
        algo_name: The name of the optimization algorithm.
        field_name: The name of the setting that is given an invalid value.
        invalid_value: The invalid value.
        error_type: The expected type of the pydantic validation error.
    """
    settings_class = OptimizationLibraryFactory().get_settings_class(algo_name)
    with pytest.raises(ValidationError) as exc_info:
        settings_class(**{field_name: invalid_value})

    errors = [(error["loc"], error["type"]) for error in exc_info.value.errors()]
    assert errors == [((field_name,), error_type)]


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_GA", "pop_size": 100},
        {"algo_name": "PYMOO_NSGA2", "pop_size": 50},
    ],
    ids=["ga", "nsga2"],
)
@pytest.mark.parametrize(
    ("problem_class", "x_opt", "f_opt"),
    [
        (
            Power2,
            array([0.5 ** (1.0 / 3.0), 0.5 ** (1.0 / 3.0), 0.0]),
            2 * 0.5 ** (2 / 3),
        ),
        (Rosenbrock, array([1.0, 1.0]), 0.0),
    ],
    ids=["power2", "rosenbrock"],
)
def test_so(execute_algo, settings, problem_class, x_opt, f_opt):
    """Test the optimization of single-objective problems.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        settings: The settings for the optimization execution.
        problem_class: The optimization problem class.
        x_opt: The design variables values at the optimum point.
        f_opt: The objective value at the optimum point.
    """
    problem = problem_class()

    # Only inequality constraints are considered.
    problem.constraints = list(problem.constraints.get_inequality_constraints())

    res = execute_algo(problem, stop_crit_n_hv=999, **tolerances, **settings)

    _assert_solution(res, x_opt, f_opt)
    assert not isinstance(res, MultiObjectiveOptimizationResult)


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_GA", "pop_size": 100},
        {"algo_name": "PYMOO_NSGA2", "pop_size": 50},
        {
            "algo_name": "PYMOO_NSGA3",
            "ref_dirs_name": "das-dennis",
            "n_partitions": 10,
            "pop_size": 600,
        },
        {
            "algo_name": "PYMOO_UNSGA3",
            "ref_dirs_name": "energy",
            "n_points": 10,
            "pop_size": 600,
        },
        {
            "algo_name": "PYMOO_RNSGA3",
            "ref_points": array([[1.0], [5.0]]),
            "pop_size": 600,
        },
    ],
    ids=["ga", "nsga2", "nsga3", "unsga3", "rnsga3"],
)
def test_so_hypervolume(execute_algo, pow2_ineq, settings):
    """Test the hypervolume convergence of a single-objective problem.

    The maximum number of iterations is set to a very high number,
    so that the problem is expected to converge according to hypervolume criterion.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        pow2_ineq: Fixture returning the problem to be optimized.
        settings: The settings for the optimization execution.
    """
    x_opt, f_opt = pow2_ineq.solution
    n_hv = 8

    res = execute_algo(
        pow2_ineq, max_iter=1000000, stop_crit_n_hv=n_hv, **tolerances, **settings
    )

    _assert_solution(res, x_opt, f_opt)
    assert res.message == (
        f"{n_hv} successive iterates of the hypervolume indicator are closer than "
        "hv_tol_rel or hv_tol_abs. GEMSEO stopped the driver."
    )


def test_hv_ref_point_change(execute_algo, caplog):
    """Test the hypervolume evaluations for reference point changes.

    Based on the Viennet problem,
    for which the reference point of the hypervolume changes constantly.

    The number of generations whose hypervolume is recalculated
    per change of the reference point
    must be lower than the hypervolume criterion.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        caplog: Fixture to access and control log capturing.
    """
    stop_crit_n_hv = 5
    with caplog.at_level(logging.DEBUG, "gemseo_pymoo"):
        execute_algo(
            Viennet(),
            "PYMOO_NSGA2",
            max_iter=1000,
            stop_crit_n_hv=stop_crit_n_hv,
            pop_size=50,
            **tolerances,
        )

    hv_update_count = sum(
        message.startswith("Updating the hypervolume value for the")
        for message in caplog.messages
    )
    ref_point_change_count = sum(
        message.startswith("The hypervolume reference point changed from")
        for message in caplog.messages
    )
    assert ref_point_change_count > 0
    assert hv_update_count / ref_point_change_count < stop_crit_n_hv


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_GA", "pop_size": 2**10},
        {"algo_name": "PYMOO_NSGA2", "pop_size": 2**10},
        {"algo_name": "PYMOO_NSGA3", "ref_dirs_name": "energy", "n_points": 10},
        {"algo_name": "PYMOO_UNSGA3", "ref_dirs_name": "energy", "n_points": 10},
        {"algo_name": "PYMOO_RNSGA3", "ref_points": array([[1.0], [5.0]])},
    ],
    ids=["ga", "nsga2", "nsga3", "unsga3", "rnsga3"],
)
# The values are analytical. For Power2, the inequality constraints read
# -x_i**3 + 0.5 <= 0, i.e. x_i**3 >= 0.5, for i = 0, 1, so the smallest feasible
# integers are x0 = x1 = 1, while x2 is unconstrained and set to 0: f = 2.
# For Rosenbrock, the integer optimum is the continuous one, (1, 1), with f = 0.
@pytest.mark.parametrize(
    ("problem_class", "x_opt", "f_opt"),
    [
        (Power2, array([1, 1, 0]), 2),
        (Rosenbrock, array([1, 1]), 0),
    ],
    ids=["power2", "rosenbrock"],
)
def test_so_integer(
    execute_algo, integer_settings, settings, problem_class, x_opt, f_opt
):
    """Test the optimization of single-objective problems with integer variables.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        integer_settings: Fixture returning the settings for integer variables.
        settings: The settings for the optimization execution.
        problem_class: The optimization problem class.
        x_opt: The design variables values at the optimum point.
        f_opt: The objective value at the optimum point.
    """
    problem = problem_class()
    variable = problem.design_space.variables["x"]
    size = variable.size
    lower_bound = variable.lower_bound
    upper_bound = variable.upper_bound
    # Replace real variable with integer variable in the design space
    problem.design_space.remove_variable("x")
    problem.design_space.add_variable(
        "x",
        size=size,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        type_=VariableType.INTEGER,
    )

    # Only inequality constraints are considered.
    problem.constraints = list(problem.constraints.get_inequality_constraints())

    res = execute_algo(
        problem,
        max_iter=2**11,
        stop_crit_n_hv=999,
        **tolerances,
        **integer_settings,
        **settings,
    )

    _assert_solution(res, x_opt, f_opt)


@pytest.mark.parametrize(
    "ref_dirs_settings",
    [
        {"ref_dirs_name": "energy", "n_points": 90},
        {"ref_dirs_name": "das-dennis", "n_partitions": 20},
        {
            "ref_dirs_name": "multi-layer",
            "n_partitions": 5,
            "scaling_1": 1.0,
            "scaling_2": 0.5,
        },
        {"ref_dirs_name": "layer-energy", "partitions": array([3])},
    ],
    ids=["energy", "das-dennis", "multi-layer", "layer-energy"],
)
@pytest.mark.parametrize("algo_name", ["PYMOO_NSGA3", "PYMOO_UNSGA3"])
def test_ref_directions(execute_algo, pow2_ineq, ref_dirs_settings, algo_name):
    """Test the different reference directions.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        pow2_ineq: Fixture returning the problem to be optimized.
        ref_dirs_settings: The reference direction settings.
        algo_name: The name of the optimization algorithm.
    """
    x_opt, f_opt = pow2_ineq.solution

    res = execute_algo(
        pow2_ineq,
        algo_name,
        max_iter=500,
        pop_size=20,
        stop_crit_n_hv=999,
        **tolerances,
        **ref_dirs_settings,
    )

    _assert_solution(res, x_opt, f_opt)


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_NSGA2", "pop_size": 50, "max_iter": 900},
        {
            "algo_name": "PYMOO_NSGA3",
            "ref_dirs_name": "das-dennis",
            "n_partitions": 20,
            "pop_size": 50,
            "max_iter": 1300,
        },
        {
            "algo_name": "PYMOO_UNSGA3",
            "ref_dirs_name": "das-dennis",
            "n_partitions": 20,
            "pop_size": 50,
            "max_iter": 1100,
        },
        {"algo_name": "PYMOO_RNSGA3", "mu": 0.5, "pop_size": 50, "max_iter": 1300},
    ],
    ids=["nsga2", "nsga3", "unsga3", "rnsga3"],
)
# The references are analytical, i.e. independent of the algorithms.
#
# Chankong-Haimes: the utopia point is (10.1, -217.739021).
# f1 is minimal at the projection of (2, 1) on the line x - 3y + 10 = 0,
# giving 2 + 81/10, and f2 is minimal on the circle x**2 + y**2 = 225.
# Since f1 + f2 = (x + 2.5)**2 - 0.25, the segment x = -2.5 of the Pareto set maps
# to f1 = 22.25 + t, f2 = -22.5 - t with t = (y - 1)**2.
# The point of this segment closest to the utopia point has t = (b - a) / 2 and
# lies at distance (a + b) / sqrt(2),
# with a = 22.25 - 10.1 and b = -22.5 + 217.739021,
# i.e. y = 10.56789 and a distance of 146.6462.
#
# Viennet: the utopia point is (0, 15, -0.1).
# f1 and f3 are minimal at the origin, and f2 at (-2, -1).
# The point closest to it, found by minimizing the distance to the utopia point
# over the design space (not with pymoo), is (-0.476509, 0.319314),
# at distance 0.678640.
#
# The tolerances only absorb the approximation of the Pareto front by the algorithms;
# they exceed by 40 % to 100 % the largest errors observed with the seeds 1 to 10.
# The evaluation budget of each algorithm is the smallest one, in steps of 200,
# keeping this margin for both problems and all these seeds.
@pytest.mark.parametrize(
    ("problem_class", "x_utopia_neighbors", "distance_from_utopia", "atol", "rtol"),
    [
        (ChankongHaimes, array([[-2.5, 10.56789]]), 146.6462, 0.5, 0.05),
        (Viennet, array([[-0.476509, 0.319314]]), 0.678640, 0.1, 3e-2),
    ],
    ids=["chankong-haimes", "viennet"],
)
def test_mo(
    execute_algo,
    settings,
    problem_class,
    x_utopia_neighbors,
    distance_from_utopia,
    atol,
    rtol,
):
    """Test the optimization of multi-objectives problems.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        settings: The settings for the optimization execution.
        problem_class: The optimization problem class.
        x_utopia_neighbors: The analytical design point of the Pareto front
            closest to the utopia point.
        distance_from_utopia: The analytical distance
            of this point to the utopia point.
        atol: The absolute tolerance on the design point.
        rtol: The relative tolerance on the distance.
    """
    problem = problem_class()

    # The hypervolume stopping criterion is disabled
    # so that the approximation depends only on the evaluation budget.
    settings = dict(stop_crit_n_hv=999, **tolerances, **settings)

    # Adjust reference points dimensionality according to number of objectives.
    if settings["algo_name"] == "PYMOO_RNSGA3":
        settings["ref_points"] = ones((2, problem.objective.dim))

    res = execute_algo(problem, **settings)

    assert_allclose(res.pareto_front.x_utopia_neighbors, x_utopia_neighbors, atol=atol)

    assert res.pareto_front.distance_from_utopia == pytest.approx(
        distance_from_utopia, rel=rtol
    )


def test_mo_integer(mo_knapsack, integer_settings, assert_pareto_front):
    """Test the optimization of a multi-objective problems with integer variables.

    This test allows Pymoo to handle the termination criterion.

    Args:
        mo_knapsack: Fixture returning the problem to be optimized.
        integer_settings: Fixture returning the settings for integer variables.
        assert_pareto_front: Fixture to compare a Pareto front with the exact one.
    """
    algo_name = "PYMOO_NSGA2"
    factory = OptimizationLibraryFactory()
    settings = factory.get_settings_class(algo_name)(
        max_iter=800, pop_size=100, stop_crit_n_hv=10, **tolerances, **integer_settings
    )

    # Manually change the maximum number of generations allowed for Pymoo.
    library = factory.create(algo_name)
    library.pymoo_n_gen = 20
    res = library.execute(mo_knapsack, settings=settings)

    # The exact Pareto front, obtained by enumerating the 2**10 designs.
    exact_f_optima = array([
        [0.0, 0.0],
        [-87.0, 1.0],
        [-172.0, 2.0],
        [-233.0, 3.0],
        [-288.0, 4.0],
        [-293.0, 5.0],
        [-295.0, 6.0],
    ])
    # Its point closest to the utopia point.
    best_x = [0, 1, 0, 0, 0, 1, 0, 1, 1, 1]
    pareto_front = res.pareto_front
    # Every point found is in the exact Pareto front,
    # but the 20 generations do not find all of its points.
    assert_pareto_front(pareto_front.f_optima, exact_f_optima, complete=False)
    assert_array_equal(pareto_front.x_utopia_neighbors, [best_x])
    assert_array_equal(pareto_front.f_utopia_neighbors, [[-293.0, 5.0]])


@pytest.mark.parametrize(
    ("problem_name", "settings"),
    [
        ("pow2_ineq", {"normalize_design_space": True}),
        ("pow2_ineq", {"normalize_design_space": False}),
        ("pow2_unconstrained", {"stop_crit_n_x": 999}),
    ],
    ids=["constrained-normalized", "constrained-not-normalized", "unconstrained"],
)
def test_multiprocessing(execute_algo, request, problem_name, settings):
    """Test the multiprocessing option.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        request: Fixture giving access to the requesting test context.
        problem_name: The name of the fixture returning the problem to be optimized.
        settings: The settings of the algorithm specific to the problem.
    """
    problem = request.getfixturevalue(problem_name)
    x_opt, f_opt = problem.solution

    res = execute_algo(
        problem,
        "PYMOO_NSGA2",
        max_iter=800,
        pop_size=50,
        n_processes=2,
        **settings,
    )

    _assert_solution(res, x_opt, f_opt)


@pytest.mark.parametrize(
    "build_case",
    [
        lambda: (Viennet(), {"algo_name": "PYMOO_GA"}),
        lambda: (
            Rosenbrock(l_b=0, u_b=0),
            {
                "algo_name": "PYMOO_GA",
                "mutation": PolynomialMutation(),
                "normalize_design_space": False,
            },
        ),
        lambda: (
            Rosenbrock(),
            {
                "algo_name": "PYMOO_NSGA3",
                "ref_dirs_name": "layer-energy",
                "partitions": array([1, 5]),
            },
        ),
    ],
    ids=[
        "ga-multi-objective",
        "polynomial-mutation-equal-bounds",
        "nsga3-partitions-size-mismatch",
    ],
)
def test_execution_exceptions(build_case, snapshot):
    """Test different exceptions raised during the optimization execution.

    The settings are built before the execution,
    so that a validation error of the settings is not taken for the expected error.

    Args:
        build_case: A function returning the problem to be optimized
            and the settings for the optimization execution.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    problem, settings = build_case()
    factory = OptimizationLibraryFactory()
    settings_ = factory.get_settings_class(settings.pop("algo_name"))(**settings)
    with assert_exception(ValueError, snapshot):
        factory.execute(problem, settings_)


def test_hypervolume_check_particularities(
    execute_algo, mo_knapsack, integer_settings, caplog
):
    """Test the hypervolume stop criterion with an unfeasible problem.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        mo_knapsack: Fixture returning the problem to be optimized.
        integer_settings: Fixture returning the settings for integer variables.
        caplog: Fixture to access and control log capturing.
    """
    caplog.set_level(logging.DEBUG, "gemseo_pymoo")

    # Make the knapsack problem unfeasible.
    mo_knapsack.add_constraint(
        ArrayFunction(
            lambda x: ones(1),
            name="unfeasible",
            f_type=ArrayFunction.FunctionType.INEQ,
        )
    )

    n_hv = 5
    execute_algo(
        mo_knapsack,
        "PYMOO_NSGA2",
        max_gen=n_hv + 1,
        pop_size=2,
        stop_crit_n_hv=n_hv,
        **integer_settings,
    )

    assert (
        "Generation 1 does not yield any feasible solution. "
        "Current hypervolume set to 0!"
    ) in caplog.messages
    assert (
        f"Last {n_hv} generations did not yield any feasible solution. "
        "Hypervolume stopping criterion is ignored!"
    ) in caplog.messages


def test_log_integer_problem(execute_algo, mo_knapsack, integer_settings, caplog):
    """Test the warning message for integer problems with default operators.

    Here we only check the `_run` method, not the results.
    Only one iteration is used
    to ensure that the initial point of the design space is evaluated
    because it corresponds to an integer value.
    If more iterations are used,
    floating values will be proposed by Pymoo's default sampling operator
    and an exception will be raised when the database is exported to a dataset.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        mo_knapsack: Fixture returning the problem to be optimized.
        integer_settings: Fixture returning the settings for integer variables.
        caplog: Fixture to access and control log capturing.
    """
    # The default sampling operator is deliberately kept.
    settings = {k: v for k, v in integer_settings.items() if k != "sampling"}
    execute_algo(mo_knapsack, "PYMOO_NSGA2", max_iter=1, **settings)

    assert (
        "gemseo_pymoo.algos.opt.pymoo",
        logging.WARNING,
        "Pymoo's default sampling operator may not be suitable for integer variables.",
    ) in caplog.record_tuples
