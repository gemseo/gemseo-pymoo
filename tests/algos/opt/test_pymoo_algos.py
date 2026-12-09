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
from gemseo.enum import VariableType
from gemseo.optimization.factory import OptimizationLibraryFactory
from gemseo.optimization.multiobjective_result import MultiObjectiveOptimizationResult
from gemseo.problem.multiobjective_optimization.binh_korn import BinhKorn
from gemseo.problem.optimization.power_2 import Power2
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.util.testing.helper import assert_exception
from numpy import all as np_all
from numpy import any as np_any
from numpy import array
from numpy import hstack as np_hstack
from numpy.testing import assert_allclose
from pydantic import ValidationError
from pymoo.operators.crossover.sbx import SimulatedBinaryCrossover
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling

from gemseo_pymoo.algos.opt.settings.nsga2_settings import PYMOO_NSGA2_Settings
from gemseo_pymoo.problems.analytical.chankong_haimes import ChankongHaimes
from gemseo_pymoo.problems.analytical.knapsack import MultiObjectiveKnapsack
from gemseo_pymoo.problems.analytical.viennet import Viennet

if TYPE_CHECKING:
    from gemseo.optimization import OptimizationProblem

tolerances = {"ftol_rel": 0.0, "ftol_abs": 0.0, "xtol_rel": 0.0, "xtol_abs": 0.0}
integer_settings = {"normalize_design_space": False, "stop_crit_n_x": 99}
integer_operators = {
    "sampling": IntegerRandomSampling(),
    "crossover": SimulatedBinaryCrossover(repair=RoundingRepair()),
    "mutation": PolynomialMutation(prob=1.0, eta=3.0, repair=RoundingRepair()),
}


class DummyMutation:
    """Dummy mutation operator."""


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


@pytest.fixture
def opt_factory() -> OptimizationLibraryFactory:
    """Create an optimizer factory instance.

    Returns:
        An `OptimizationLibraryFactory` instance.
    """
    return OptimizationLibraryFactory()


@pytest.mark.parametrize(
    ("algo_name", "invalid_settings"),
    [
        ("PYMOO_NSGA2", {"pop_size": "Foo"}),
        ("PYMOO_NSGA3", {"ref_dirs_name": 1}),
        ("PYMOO_UNSGA3", {"ref_dirs_name": 1}),
        ("PYMOO_RNSGA3", {"ref_points": "Foo"}),
        ("PYMOO_GA", {"max_gen": False}),
        ("PYMOO_NSGA2", {"mutation": DummyMutation()}),
    ],
    ids=[
        "nsga2-pop_size",
        "nsga3-ref_dirs_name",
        "unsga3-ref_dirs_name",
        "rnsga3-ref_points",
        "ga-max_gen",
        "nsga2-mutation",
    ],
)
def test_operators_settings(opt_factory, algo_name, invalid_settings):
    """Pydantic models validation error.

    Args:
        opt_factory: Fixture returning an optimizer factory.
        algo_name: The name of the optimization algorithm.
        invalid_settings: The invalid settings that must raise a validation error.
    """
    settings = {
        "max_iter": 1,
        "selection": None,
        "sampling": IntegerRandomSampling(),
        "crossover": SimulatedBinaryCrossover(),
        "mutation": PolynomialMutation(),
    }

    lib = opt_factory.create(algo_name)
    with pytest.raises(ValidationError):
        lib.ALGORITHM_INFOS[algo_name].settings_class(**{
            **settings,
            **invalid_settings,
        })


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_GA", "pop_size": 100},
        {"algo_name": "PYMOO_NSGA2", "pop_size": 50},
    ],
)
@pytest.mark.parametrize(
    ("problem_class", "x_opt", "f_opt"),
    [
        (Power2, array([0.5 ** (1.0 / 3.0), 0.5 ** (1.0 / 3.0), 0]), 1.26),
        (Rosenbrock, array([1, 1]), 0),
    ],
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

    settings = dict(stop_crit_n_hv=999, **tolerances, **settings)
    res = execute_algo(problem, **settings)

    assert_allclose(x_opt, res.x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)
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
)
def test_so_hypervolume(execute_algo, pow2_ineq, settings, caplog):
    """Test the hypervolume convergence of a single-objective problem.

    The maximum number of iterations is set to a very high number,
    so that the problem is expected to converge according to hypervolume criterion.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        pow2_ineq: Fixture returning the problem to be optimized.
        settings: The settings for the optimization execution.
        caplog: Fixture to access and control log capturing.
    """
    x_opt, f_opt = pow2_ineq.solution

    settings = dict(max_iter=1000000, stop_crit_n_hv=8, **tolerances, **settings)
    res = execute_algo(pow2_ineq, **settings)

    assert_allclose(x_opt, res.x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)

    assert any(
        "8 successive iterates of the hypervolume indicator are closer than "
        "hv_tol_rel or hv_tol_abs." in message
        for message in caplog.messages
    )


def test_hv_ref_point_change(opt_factory, caplog):
    """Test the hypervolume evaluations for reference point changes.

    Based on the Viennet problem for which there are constant changes of the reference
    point of the hypervolume.

    The amount of hypervolume recalculated generations per reference point change must
    be lower than the hypervolume criterion.

    Args:
        opt_factory: Fixture returning an optimizer factory.
        caplog: Fixture to access and control log capturing.
    """
    settings = PYMOO_NSGA2_Settings(
        max_iter=1000, stop_crit_n_hv=5, pop_size=50, **tolerances
    )
    problem = Viennet()
    algo_name = "PYMOO_NSGA2"
    opt_lib = opt_factory.create(name=algo_name)

    with caplog.at_level(logging.DEBUG, "gemseo_pymoo"):
        opt_lib.execute(problem, settings=settings)

    hv_update_count = sum(
        message.startswith("Updating the hypervolume value for the")
        for message in caplog.messages
    )
    ref_point_change_count = sum(
        message.startswith("The hypervolume reference point changed from")
        for message in caplog.messages
    )
    assert hv_update_count / ref_point_change_count < settings.stop_crit_n_hv


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_GA", "pop_size": 2**10},
        {"algo_name": "PYMOO_NSGA2", "pop_size": 2**10},
        {"algo_name": "PYMOO_NSGA3", "ref_dirs_name": "energy", "n_points": 10},
        {"algo_name": "PYMOO_UNSGA3", "ref_dirs_name": "energy", "n_points": 10},
        {"algo_name": "PYMOO_RNSGA3", "ref_points": array([[1.0], [5.0]])},
    ],
)
@pytest.mark.parametrize(
    ("problem_class", "args", "kwargs", "x_opt", "f_opt"),
    [
        (Power2, [], {}, array([1, 1, 0]), 2),
        (Rosenbrock, [], {}, array([1, 1]), 0),
    ],
)
def test_so_integer(execute_algo, settings, problem_class, args, kwargs, x_opt, f_opt):
    """Test the optimization of single-objective problems with integer variables.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        settings: The settings for the optimization execution.
        problem_class: The optimization problem class.
        args: The arguments for the optimization problem class.
        kwargs: The keyword arguments for the optimization problem class.
        x_opt: The design variables values at the optimum point.
        f_opt: The objective value at the optimum point.
    """
    problem = problem_class(*args, **kwargs)
    size = problem.design_space.variables["x"].size
    lower_bound = problem.design_space.variables["x"].lower_bound
    upper_bound = problem.design_space.variables["x"].upper_bound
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

    settings = dict(
        max_iter=2**11,
        stop_crit_n_hv=999,
        **tolerances,
        **integer_operators,
        **integer_settings,
        **settings,
    )
    res = execute_algo(problem, **settings)

    assert_allclose(x_opt, res.x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)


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

    settings = dict(
        max_iter=500, pop_size=20, stop_crit_n_hv=999, **tolerances, **ref_dirs_settings
    )
    res = execute_algo(pow2_ineq, algo_name, **settings)

    assert_allclose(res.x_opt, x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)


@pytest.mark.parametrize(
    "settings",
    [
        {"algo_name": "PYMOO_NSGA2", "pop_size": 50},
        {"algo_name": "PYMOO_NSGA3", "ref_dirs_name": "das-dennis", "n_partitions": 10},
        {
            "algo_name": "PYMOO_UNSGA3",
            "ref_dirs_name": "das-dennis",
            "n_partitions": 10,
        },
        {
            "algo_name": "PYMOO_RNSGA3",
            "mu": 0.5,
            "pop_size": 50,
        },
    ],
)
@pytest.mark.parametrize(
    (
        "problem_class",
        "x_utopia_neighbors",
        "distance_from_utopia_threshold",
        "atol",
    ),
    [
        (ChankongHaimes, array([[-2.6, 10.6]]), 146.5, 5e-1),  # atol 5e-1
        (Viennet, array([[-0.46, 0.32]]), 0.7, 1e-1),
        # (BinhKorn, array([[1.34, 1.33]]), 28, 1e-1),
    ],
)
def test_mo(
    execute_algo,
    settings,
    problem_class,
    x_utopia_neighbors,
    distance_from_utopia_threshold,
    atol,
):
    """Test the optimization of multi-objectives problems.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        settings: The settings for the optimization execution.
        problem_class: The optimization problem class.
        x_utopia_neighbors: The design variables of the pareto points with the minimum
            norm.
        distance_from_utopia_threshold: The threshold to compare the pareto point with
            the minimum norm.
        atol: The absolute threshold tolerance to compare the points.
    """
    # Instantiate new problem for each test.
    problem = problem_class()

    # Adjust reference points dimensionality according to number of objectives.
    if settings["algo_name"] == "PYMOO_RNSGA3":
        reference_points = array([[1.0], [1.0]])
        n_obj = 2 if problem_class == BinhKorn else problem.objective.dim
        settings.update({"ref_points": np_hstack([reference_points] * n_obj)})

    settings = dict(max_iter=700, **tolerances, **settings)
    res = execute_algo(problem, **settings)

    assert_allclose(res.pareto_front.x_utopia_neighbors, x_utopia_neighbors, atol=atol)

    # Verify minimum norm value instead of the compromise function values.
    assert res.pareto_front.distance_from_utopia < distance_from_utopia_threshold


def test_mo_integer(opt_factory, mo_knapsack):
    """Test the optimization of a multi-objective problems with integer variables.

    This test allows Pymoo to handle the termination criterion.

    Args:
        opt_factory: Fixture returning an optimizer factory.
        mo_knapsack: Fixture returning the problem to be optimized.
    """
    settings = dict(
        max_iter=800,
        pop_size=100,
        stop_crit_n_hv=10,
        **tolerances,
        **integer_operators,
        **integer_settings,
    )

    # Instantiate library.
    algo_name = "PYMOO_NSGA2"
    lib = opt_factory.create(algo_name)

    # Manually change the maximum number of generations allowed for Pymoo.
    lib.pymoo_n_gen = 20

    settings_obj = lib.ALGORITHM_INFOS[algo_name].settings_class(**settings)
    res = lib.execute(mo_knapsack, settings=settings_obj)

    # Known solution (one of the anchor points).
    anchor_x = array([0, 1, 0, 0, 0, 1, 0, 1, 1, 1])
    anchor_f = array([-293.0, 5.0])
    assert np_any(np_all(anchor_x == res.pareto_front.x_optima, axis=1))
    assert np_any(np_all(anchor_f == res.pareto_front.f_optima, axis=1))

    # Best compromise.
    comp_x = array([0, 1, 0, 0, 0, 1, 0, 1, 1, 1])
    comp_f = array([-293.0, 5])
    assert np_any(np_all(comp_x == res.pareto_front.x_utopia_neighbors, axis=1))
    assert np_any(np_all(comp_f == res.pareto_front.f_utopia_neighbors, axis=1))


@pytest.mark.parametrize("normalize", [True, False])
def test_multiprocessing_constrained(execute_algo, pow2_ineq, normalize):
    """Test the multiprocessing option for a constrained problem.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        pow2_ineq: Fixture returning the problem to be optimized.
        normalize: Whether to normalize the design space.
    """
    x_opt, f_opt = pow2_ineq.solution

    settings = {
        "max_iter": 800,
        "pop_size": 50,
        "n_processes": 2,
        "normalize_design_space": normalize,
    }
    res = execute_algo(pow2_ineq, "PYMOO_NSGA2", **settings)

    assert_allclose(res.x_opt, x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)


def test_multiprocessing_unconstrained(execute_algo, pow2_unconstrained):
    """Test the multiprocessing option for an unconstrained problem.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        pow2_unconstrained: Fixture returning the problem to be optimized.
    """
    x_opt, f_opt = pow2_unconstrained.solution

    settings = {"max_iter": 800, "pop_size": 50, "n_processes": 2, "stop_crit_n_x": 999}
    res = execute_algo(pow2_unconstrained, "PYMOO_NSGA2", **settings)

    assert_allclose(res.x_opt, x_opt, atol=1e-1)
    assert res.f_opt == pytest.approx(f_opt, abs=1e-1)


@pytest.mark.parametrize(
    ("problem", "settings", "exception"),
    [
        (
            Viennet(),
            {"algo_name": "PYMOO_GA"},
            ValueError,
        ),
        (
            Rosenbrock(l_b=0, u_b=0),
            {
                "algo_name": "PYMOO_GA",
                "mutation": PolynomialMutation(),
                "normalize_design_space": False,
            },
            ValueError,
        ),
        (
            Rosenbrock(),
            {
                "algo_name": "PYMOO_NSGA3",
                "ref_dirs_name": "layer-energy",
                "partitions": array([1, 5]),
            },
            ValueError,
        ),
    ],
    ids=[
        "ga-multi-objective",
        "polynomial-mutation-equal-bounds",
        "nsga3-partitions-size-mismatch",
    ],
)
def test_execution_exceptions(problem, settings, exception, snapshot):
    """Test different exceptions raised during the optimization execution.

    Args:
        problem: The problem to be optimized.
        settings: The settings for the optimization execution.
        exception: The expected exception type.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    factory = OptimizationLibraryFactory()
    settings = dict(settings)
    settings_ = factory.get_settings_class(settings.pop("algo_name"))(**settings)
    with assert_exception(exception, snapshot):
        factory.execute(problem, settings_)


def test_hypervolume_check_particularities(execute_algo, mo_knapsack, caplog):
    """Test the hypervolume stop criterion with an unfeasible problem.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        mo_knapsack: Fixture returning the problem to be optimized.
        caplog: Fixture to access and control log capturing.
    """
    caplog.set_level(logging.DEBUG, "gemseo_pymoo")

    # logger = logging.getLogger(__name__)
    # logger.setLevel(logging.DEBUG)

    # Set the knapsack problem to be unfeasible.
    mo_knapsack.capacity_items = -1

    settings = dict(max_gen=6, pop_size=2, **integer_operators, **integer_settings)
    execute_algo(mo_knapsack, "PYMOO_NSGA2", **settings)

    assert any(
        message.endswith("Current hypervolume set to 0!") for message in caplog.messages
    )
    assert any(
        message.startswith("Last ")
        and message.endswith(
            " generations did not yield any feasible solution. "
            "Hypervolume stopping criterion is ignored!"
        )
        for message in caplog.messages
    )


def test_log_integer_problem(execute_algo, mo_knapsack, caplog):
    """Test the warning message for integer problems with default operators.

    Here we only check the ``_run`` method, not the results. Only one iteration is used
    to ensure that the initial point of the design space is evaluated because it
    corresponds to an integer value. If more iterations are used, floating values will
    be proposed by Pymoo's default sampling operator and an exception will be raised
    when the database is exported to a dataset.

    Args:
        execute_algo: Fixture to execute a problem with an algorithm.
        mo_knapsack: Fixture returning the problem to be optimized.
        caplog: Fixture to access and control log capturing.
    """
    message = (
        "Pymoo's default sampling operator may not be suitable for integer variables."
    )
    operators = {
        "crossover": SimulatedBinaryCrossover(repair=RoundingRepair()),
        "mutation": PolynomialMutation(prob=1.0, eta=3.0, repair=RoundingRepair()),
    }
    settings_dict = dict(max_iter=1, **operators, **integer_settings)
    execute_algo(mo_knapsack, "PYMOO_NSGA2", **settings_dict)
    assert (
        "gemseo_pymoo.algos.opt.pymoo",
        logging.WARNING,
        message,
    ) in caplog.record_tuples
