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
"""Tests for the pymoo post-processing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from gemseo.post.factory import PostFactory
from gemseo.problem.optimization.power_2 import Power2
from gemseo.util.testing.helper import assert_exception
from numpy import array
from pymoo.decomposition.aasf import AASF
from pymoo.decomposition.asf import ASF
from pymoo.decomposition.pbi import PBI
from pymoo.decomposition.perp_dist import PerpendicularDistance
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.decomposition.weighted_sum import WeightedSum

from gemseo_pymoo.post.scatter_pareto import ScatterPareto
from gemseo_pymoo.problems.analytical.chankong_haimes import ChankongHaimes
from gemseo_pymoo.problems.analytical.viennet import Viennet

if TYPE_CHECKING:
    from gemseo.optimization import OptimizationProblem


@pytest.fixture
def problem_1obj(execute_algo) -> OptimizationProblem:
    """Create an optimization problem with 1 objective ready to be post-processed.

    Args:
        execute_algo: Fixture returning a function executing an algorithm.

    Returns:
        A `Power2` instance.
    """
    power2 = Power2()
    power2.constraints = list(power2.constraints.get_inequality_constraints())
    execute_algo(power2, "PYMOO_NSGA2", max_iter=700)
    return power2


@pytest.fixture
def problem_2obj(execute_algo) -> OptimizationProblem:
    """Create an optimization problem with 2 objectives ready to be post-processed.

    Args:
        execute_algo: Fixture returning a function executing an algorithm.

    Returns:
        A `ChankongHaimes` instance.
    """
    problem = ChankongHaimes()
    execute_algo(problem, "PYMOO_NSGA2", max_iter=700)
    return problem


@pytest.fixture
def problem_3obj(execute_algo) -> OptimizationProblem:
    """Create an optimization problem with 3 objectives ready to be post-processed.

    Args:
        execute_algo: Fixture returning a function executing an algorithm.

    Returns:
        A `Viennet` instance.
    """
    problem = Viennet()
    execute_algo(problem, "PYMOO_NSGA2", max_iter=1000, pop_size=50)
    return problem


@pytest.fixture
def post_factory() -> PostFactory:
    """Create a `PostFactory` instance.

    Returns:
        A post-processing factory instance.
    """
    return PostFactory()


def test_saving(tmp_wd, post_factory, problem_2obj):
    """Test the figure saving.

    Args:
        tmp_wd: Fixture to move into a temporary working directory.
        post_factory: Fixture returning a post-processing factory.
        problem_2obj: Fixture returning the optimization problem to be post-processed.
    """
    settings_class = post_factory.get_class("Compromise").settings_class
    settings = settings_class(
        decomposition=ASF(),
        weights=array([0.3, 0.7]),
        plot_arrow=True,
        save=True,
        file_path="compromise1",
    )
    post = post_factory.execute(
        problem_2obj,
        settings,
    )
    assert len(post.output_file_paths) == 1
    for file in post.output_file_paths:
        assert Path(file).exists()


@pytest.mark.parametrize(
    ("diagram_name", "decomposition", "opts"),
    [
        ("Petal", WeightedSum(), {}),
        ("Petal", Tchebicheff(), {}),
        ("Radar", PBI(), {}),
        ("Radar", ASF(), {}),
        ("ScatterPareto", "", {"plot_arrow": True}),
        ("Compromise", AASF(beta=5), {"plot_arrow": True}),
        (
            "Compromise",
            None,
            {"plot_arrow": False},
        ),
        (
            "Compromise",
            PerpendicularDistance(),
            {"plot_arrow": False, "weights": None},
        ),
        ("HighTradeOff", "", {"plot_extra": False}),
        ("Petal", WeightedSum(), {"weights": None}),
        ("Radar", PBI(), {"weights": None}),
    ],
    ids=[
        "petal-weighted-sum",
        "petal-tchebicheff",
        "radar-pbi",
        "radar-asf",
        "scatter-pareto-with-arrow",
        "compromise-aasf-with-arrow",
        "compromise-default-decomposition",
        "compromise-perpendicular-distance-default-weights",
        "high-tradeoff-without-extra",
        "petal-default-weights",
        "radar-default-weights",
    ],
)
def test_post(
    post_factory, problem_3obj, diagram_name, decomposition, opts, snapshot_matplotlib
):
    """Test images created by the post-processes.

     The new images are compared with existing references.

    Args:
        post_factory: Fixture returning a post-processing factory.
        problem_3obj: Fixture returning the optimization problem to be post-processed.
        diagram_name: The name of the diagram.
        decomposition: The instance of the scalarization function.
        opts: The post-processing settings.
        snapshot_matplotlib: Snapshot fixture for matplotlib figures.
    """
    settings_dict = dict(file_extension="png", save=False, **opts)
    if diagram_name not in ["HighTradeOff", "ScatterPareto"]:
        settings_dict["decomposition"] = decomposition
        # An explicit `weights=None` in `opts` checks the default (equal) weights.
        settings_dict.setdefault(
            "weights", array([[0.3, 0.5, 0.7], [0.5, 0.3, 0.7], [0.5, 0.7, 0.3]])
        )

    settings_class = post_factory.get_class(diagram_name).settings_class
    settings = settings_class(**settings_dict)
    post_factory.execute(problem_3obj, settings)


def test_exceptions_scatter(problem_1obj, snapshot):
    """Test the exception raised by the Scatter post-processing for 1 objective.

    Args:
        problem_1obj: Fixture returning the single-objective
            optimization problem to be post-processed.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    post = ScatterPareto(problem_1obj)
    settings = ScatterPareto.settings_class(
        save=False,
        points=array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
        points_labels=["a", "b", "c"],
    )
    with assert_exception(ValueError, snapshot):
        post.execute(settings=settings)


@pytest.mark.parametrize(
    ("settings", "exception"),
    [
        (
            {
                "decomposition": ASF(),
                "weights": array([1.0, 2.0]),
            },
            ValueError,
        ),
    ],
    ids=["weights-size-mismatch"],
)
def test_exceptions_compromise(
    post_factory, problem_1obj, settings, exception, snapshot
):
    """Test different exceptions raised during the Compromise post-processing execution.

    Args:
        post_factory: Fixture returning a post-processing factory.
        problem_1obj: Fixture returning the optimization problem to be post-processed.
        settings: The post-processing settings.
        exception: The expected exception type.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    settings_class = post_factory.get_class("Compromise").settings_class
    settings_obj = settings_class(save=False, **settings)
    with assert_exception(exception, snapshot):
        post_factory.execute(problem_1obj, settings_obj)


@pytest.mark.parametrize(
    ("diagram", "settings", "exception"),
    [
        (
            "Petal",
            {
                "decomposition": ASF(),
                "weights": array([1.0, 2.0, 3.0]),
            },
            ValueError,
        ),
        (
            "Radar",
            {
                "decomposition": ASF(),
                "weights": array([1.0, 2.0]),
            },
            ValueError,
        ),
    ],
    ids=["petal-weights-size-mismatch", "radar-with-2-objectives"],
)
def test_exceptions_diagrams(
    post_factory, problem_2obj, diagram, settings, exception, snapshot
):
    """Test different exceptions raised during the Diagrams post-processing execution.

    Args:
        post_factory: Fixture returning a post-processing factory.
        problem_2obj: Fixture returning the optimization problem to be post-processed.
        diagram: The type of diagram to be created.
        settings: The post-processing settings.
        exception: The expected exception type.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    settings_class = post_factory.get_class(diagram).settings_class
    settings_obj = settings_class(save=False, **settings)
    with assert_exception(exception, snapshot):
        post_factory.execute(problem_2obj, settings_obj)
