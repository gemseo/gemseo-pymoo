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

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from gemseo.optimization.factory import OptimizationLibraryFactory
from gemseo.post.factory import PostFactory
from gemseo.problem.optimization.power_2 import Power2
from numpy import array
from pydantic import ValidationError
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
def problem_1obj() -> OptimizationProblem:
    """Create an optimization problem with 1 objective ready to be post-processed.

    Returns:
        A :class:`.Power2` instance.
    """
    power2 = Power2()
    power2.constraints = list(power2.constraints.get_inequality_constraints())
    factory = OptimizationLibraryFactory()
    settings_class = factory.get_settings_class("PYMOO_NSGA2")
    settings = settings_class(max_iter=700)
    factory.execute(power2, settings)
    return power2


@pytest.fixture
def problem_2obj() -> OptimizationProblem:
    """Create an optimization problem with 2 objectives ready to be post-processed.

    Returns:
        A :class:`.ChankongHaimes` instance.
    """
    problem = ChankongHaimes()
    factory = OptimizationLibraryFactory()
    settings_class = factory.get_settings_class("PYMOO_NSGA2")
    settings = settings_class(max_iter=700)
    factory.execute(problem, settings)
    return problem


@pytest.fixture
def problem_3obj() -> OptimizationProblem:
    """Create an optimization problem with 3 objectives ready to be post-processed.

    Returns:
        A :class:`.Viennet` instance.
    """
    problem = Viennet()
    factory = OptimizationLibraryFactory()
    settings_class = factory.get_settings_class("PYMOO_NSGA2")
    settings = settings_class(max_iter=1000, pop_size=50)
    factory.execute(problem, settings)
    return problem


@pytest.fixture
def post_factory() -> PostFactory:
    """Create a :class:`gemseo.post.post_factory.PostFactory` instance.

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
            {"plot_arrow": False},
        ),
        ("HighTradeOff", "", {"plot_extra": False}),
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
        settings_dict.update(
            decomposition=decomposition,
            weights=array([[0.3, 0.5, 0.7], [0.5, 0.3, 0.7], [0.5, 0.7, 0.3]]),
        )

    # Check "weights = None" option.
    # For PerpendicularDistance, provide default weights as numpy array
    # since Compromise._plot() cannot mutate immutable settings in GEMSEO 7
    if diagram_name == "Compromise" and isinstance(
        decomposition, PerpendicularDistance
    ):
        settings_dict.pop("weights", None)
        # Use default equal weights for 3 objectives
        settings_dict["weights"] = array([[1 / 3, 1 / 3, 1 / 3]])

    settings_class = post_factory.get_class(diagram_name).settings_class
    settings = settings_class(**settings_dict)
    post = post_factory.execute(problem_3obj, settings)

    # Cover Arrow3D and Annotation3D draw methods.
    if diagram_name == "Compromise" and opts.get("plot_arrow", False):
        fig_name = f"compromise_{decomposition.__class__.__name__}_1"
        post.figures[fig_name].draw(post.figures[fig_name].canvas.get_renderer())

    for figure in post.figures.values():
        assert snapshot_matplotlib == figure


@pytest.mark.parametrize(
    ("single_objective", "settings", "expectation"),
    [
        (
            True,
            {
                "points": array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
                "points_labels": ["a", "b", "c"],
            },
            pytest.raises(ValueError),
        ),
        (
            False,
            {
                "points": array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
                "points_labels": ["a", "b"],
            },
            pytest.raises(ValidationError),
        ),
    ],
)
def test_exceptions_scatter(
    problem_1obj, problem_2obj, single_objective, settings, expectation
):
    """Test different exceptions raised during the Scatter post-processing execution.

    Args:
        problem_1obj: Fixture returning the single-objective
            optimization problem to be post-processed.
        problem_2obj: Fixture returning the multi-objective
            optimization problem to be post-processed.
        single_objective: Whether to use the single-objective optimization problem.
        settings: The post-processing settings.
        expectation: The expected exception to be raised.
    """
    problem = problem_1obj if single_objective else problem_2obj

    post = ScatterPareto(problem)
    with expectation:
        settings_obj = ScatterPareto.settings_class(save=False, **settings)
        post.execute(settings=settings_obj)


@pytest.mark.parametrize(
    ("settings", "expectation"),
    [
        (
            {
                "decomposition": "unknown",
                "weights": array([1.0]),
            },
            pytest.raises(
                TypeError,
                match=re.escape(
                    "The scalarization function must be an instance of "
                    "pymoo.core.Decomposition."
                ),
            ),
        ),
        (
            {
                "decomposition": ASF(),
                "weights": array([1.0, 2.0]),
            },
            pytest.raises(
                ValueError,
                match=re.escape(
                    "You must provide exactly one weight for each objective function"
                ),
            ),
        ),
    ],
)
def test_exceptions_compromise(post_factory, problem_1obj, settings, expectation):
    """Test different exceptions raised during the Compromise post-processing execution.

    Args:
        post_factory: Fixture returning a post-processing factory.
        problem_1obj: Fixture returning the optimization problem to be post-processed.
        settings: The post-processing settings.
        expectation: The expected exception to be raised.
    """
    with expectation:
        settings_class = post_factory.get_class("Compromise").settings_class
        settings_obj = settings_class(save=False, **settings)
        post_factory.execute(problem_1obj, settings_obj)


@pytest.mark.parametrize(
    ("diagram", "settings", "expectation"),
    [
        (
            "Petal",
            {
                "decomposition": "unknown",
                "weights": [1.0, 2.0],
            },  # error unknown is not instance of Decomposition
            pytest.raises(
                TypeError,
                match=re.escape(
                    "The scalarization function must be an instance of "
                    "pymoo.core.Decomposition."
                ),
            ),
        ),
        (
            "Petal",
            {
                "decomposition": ASF(),
                "weights": array([1.0, 2.0, 3.0]),
            },
            pytest.raises(
                ValueError,
                match=re.escape("provide exactly one weight for each objective"),
            ),
        ),
        (
            "Radar",
            {
                "decomposition": ASF(),
                "weights": array([1.0, 2.0]),
            },
            pytest.raises(
                ValueError,
                match=re.escape(
                    "The Radar post-processing is only suitable for optimization "
                    "problems with at least 3 objective functions!"
                ),
            ),
        ),
    ],
)
def test_exceptions_diagrams(
    post_factory, problem_2obj, diagram, settings, expectation
):
    """Test different exceptions raised during the Diagrams post-processing execution.

    Args:
        post_factory: Fixture returning a post-processing factory.
        problem_2obj: Fixture returning the optimization problem to be post-processed.
        diagram: The type of diagram to be created.
        settings: The post-processing settings.
        expectation: The expected exception to be raised.
    """
    with expectation:
        settings_class = post_factory.get_class(diagram).settings_class
        settings_obj = settings_class(save=False, **settings)
        post_factory.execute(problem_2obj, settings_obj)
