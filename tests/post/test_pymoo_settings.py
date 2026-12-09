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
#        :author: Gilberto RUIZ JIMENEZ
"""Tests for the pymoo post-processing settings."""

from __future__ import annotations

import pytest
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy.testing import assert_array_equal
from pydantic import ValidationError

from gemseo_pymoo.post.compromise_settings import Compromise_Settings
from gemseo_pymoo.post.petal_settings import Petal_Settings
from gemseo_pymoo.post.radar_settings import Radar_Settings
from gemseo_pymoo.post.scatter_pareto_settings import ScatterPareto_Settings

_settings = pytest.mark.parametrize(
    ("settings_model", "setting_name"),
    [
        (ScatterPareto_Settings, "points"),
        (Radar_Settings, "weights"),
        (Petal_Settings, "weights"),
        (Compromise_Settings, "weights"),
    ],
    ids=["scatter-pareto", "radar", "petal", "compromise"],
)


@_settings
def test_array_validation_accepts_valid_array(settings_model, setting_name):
    """Test that the array validator keeps an array with enough items.

    Args:
        settings_model: The settings class.
        setting_name: The name of the array setting.
    """
    value = array([[1.0, 2.0], [2.0, 5.0]])
    settings = settings_model(**{setting_name: value})
    assert_array_equal(getattr(settings, setting_name), value)


@_settings
def test_array_validation_rejects_too_few_items(settings_model, setting_name, snapshot):
    """Test that the array validator rejects an array with too few items.

    Args:
        settings_model: The settings class.
        setting_name: The name of the array setting.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    with assert_exception(ValueError, snapshot):
        settings_model(**{setting_name: array([[1.0], [2.0], [3.0]])})


@pytest.mark.parametrize(
    ("settings_model", "settings", "exception"),
    [
        (
            ScatterPareto_Settings,
            {
                "points": array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
                "points_labels": ["a", "b"],
            },
            ValidationError,
        ),
        (
            Compromise_Settings,
            {"decomposition": "unknown", "weights": array([1.0])},
            TypeError,
        ),
        (
            Petal_Settings,
            {"decomposition": "unknown", "weights": [1.0, 2.0]},
            TypeError,
        ),
    ],
    ids=[
        "scatter-pareto-labels-size-mismatch",
        "compromise-unknown-decomposition",
        "petal-unknown-decomposition",
    ],
)
def test_invalid_settings(settings_model, settings, exception, snapshot):
    """Test the exceptions raised when building invalid settings.

    Args:
        settings_model: The settings class.
        settings: The invalid settings.
        exception: The expected exception type.
        snapshot: Fixture to compare the exception message with a snapshot.
    """
    with assert_exception(exception, snapshot):
        settings_model(save=False, **settings)
