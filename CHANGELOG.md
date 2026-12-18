<!--
Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

<!--
Changelog titles are:
- Added: for new features.
- Changed: for changes in existing functionality.
- Deprecated: for soon-to-be removed features.
- Removed: for now removed features.
- Fixed: for any bug fixes.
- Security: in case of vulnerabilities.
-->

# Changelog

All notable changes of this project will be documented here.

  The format is based on
  [Keep a Changelog](https://keepachangelog.com/en/1.0.0)
  and this project adheres to
  [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed

- GEMSEO 7 is now required.
- The optimization settings classes are renamed and moved to the public package ``gemseo_pymoo.algos.opt.settings``:
    - ``GASettings`` is now ``PYMOO_GA_Settings``,
    - ``NSGA2Settings`` is now ``PYMOO_NSGA2_Settings``,
    - ``NSGA3Settings`` is now ``PYMOO_NSGA3_Settings``,
    - ``RNSGA3Settings`` is now ``PYMOO_RNSGA3_Settings``,
    - ``UNSGA3Settings`` is now ``PYMOO_UNSGA3_Settings``.
- The base optimization settings classes are in the public modules ``gemseo_pymoo.algos.opt.base_pymoo_settings`` and ``gemseo_pymoo.algos.opt.base_scaled_pymoo_algorithms_settings``;
  ``RefDirsNames`` is defined in the latter.
- The post-processing settings classes are renamed:
    - ``CompromisePostSettings`` is now ``Compromise_Settings``,
    - ``HighTradeOffPostSettings`` is now ``HighTradeOff_Settings``,
    - ``PetalPostSettings`` is now ``Petal_Settings``,
    - ``RadarPostSettings`` is now ``Radar_Settings``,
    - ``ScatterParetoPostSettings`` is now ``ScatterPareto_Settings``.
- The ``PymooAlgorithmDescription.Settings`` attribute is replaced by ``PymooAlgorithmDescription.settings_class``.
- The ``Settings`` attribute of the post-processing classes (``Compromise``, ``HighTradeOff``, ``MultiObjectiveDiagram``, ``Petal``, ``Radar``, ``ScatterPareto``)
  is replaced by ``settings_class``.

### Removed

- The 16 public constants of ``PymooOpt`` are removed:
    - ``PymooOpt.N_PROCESSES``,
    - ``PymooOpt.MAX_GEN``,
    - ``PymooOpt.HV_TOL_REL``,
    - ``PymooOpt.HV_TOL_ABS``,
    - ``PymooOpt.STOP_CRIT_N_HV``,
    - ``PymooOpt.CROSSOVER_OPERATOR``,
    - ``PymooOpt.MUTATION_OPERATOR``,
    - ``PymooOpt.SAMPLING_OPERATOR``,
    - ``PymooOpt.SELECTION_OPERATOR``,
    - ``PymooOpt.EVOLUTIONARY_OPERATORS``,
    - ``PymooOpt.PYMOO_GA``,
    - ``PymooOpt.PYMOO_NSGA2``,
    - ``PymooOpt.PYMOO_NSGA3``,
    - ``PymooOpt.PYMOO_UNSGA3``,
    - ``PymooOpt.PYMOO_RNSGA3``,
    - ``PymooOpt.LIBRARY_NAME``.
- The ``gemseo_pymoo.algos.opt.pymoo.EvolutionaryOperatorTypes`` public type is removed (now protected).
- The ``gemseo_pymoo.post.base_weighted_pymoo_post_algorithms_settings.copy_field_opt`` public function is removed (now protected).
- Support for Python 3.10.
- The package ``gemseo_pymoo.problems`` is removed; use the problems of GEMSEO instead:
    - ``ChankongHaimes`` from ``gemseo.problem.multiobjective_optimization.chankong_haimes``,
    - ``Knapsack`` from ``gemseo.problem.optimization.knapsack``,
    - ``MultiObjectiveKnapsack`` from ``gemseo.problem.multiobjective_optimization.multi_objective_knapsack``,
    - ``Viennet`` from ``gemseo.problem.multiobjective_optimization.viennet``,
      whose arguments ``lower_bound`` and ``upper_bound`` are renamed ``l_b`` and ``u_b``,
      whose ``initial_guess`` can no longer be ``None`` and defaults to ``(0, 0)``,
      and whose objective is named ``"Viennet"`` instead of ``"viennet"``,
    - ``create_random_knapsack_problem`` is replaced by ``Knapsack.create_random`` and ``MultiObjectiveKnapsack.create_random``,
      which use the seed of GEMSEO by default instead of 1;
      pass ``seed=1`` to use the seed of the removed function,
    - the objectives of ``ChankongHaimes``, ``Knapsack`` and ``MultiObjectiveKnapsack`` are named after their classes, instead of ``"changkong_haimes"`` and ``"knapsack"``,
    - the methods ``compute_objective`` and ``compute_objective_jacobian`` of ``ChankongHaimes`` and ``Viennet``,
      and ``compute_constraint_1``, ``compute_constraint_2``, ``compute_constraint_1_jacobian`` and ``compute_constraint_2_jacobian`` of ``ChankongHaimes``,
      have no public equivalent in GEMSEO,
    - the attributes ``values``, ``weights``, ``capacity_items`` and ``capacity_weight``
      and the methods ``compute_knapsack_value``, ``compute_knapsack_weight`` and ``compute_knapsack_items`` of the knapsack problems
      have no public equivalent in GEMSEO,
    - the knapsack problems of GEMSEO reject a ``capacity_items`` lower than 1, a ``capacity_weight`` lower than or equal to 0 and empty ``values``.

### Fixed

- The Pymoo library now correctly overloads the ``BaseOptimizationLibrary._get_result()`` method, which allows it to
  return either an ``OptimizationResult`` or a ``MultiObjectiveOptimizationResult`` depending on the type of problem
  that was solved.
- ``Petal`` and ``Radar`` now use equal weights when ``weights`` is ``None``, instead of raising a ``ValueError``.
- ``Compromise``, ``Petal`` and ``Radar`` no longer modify the ``weights`` of the settings passed by the user.

## Version 5.0.0 (October 2025)

### Added

- Support for Python 3.13.

### Removed

- Support for Python 3.9.

### Changed

- ``PymooProblem`` class must now be imported from
``gemseo_pymoo.algos.opt.core.pymoo_problem``
(instead of ``gemseo_pymoo.algos.opt.core.pymoo_problem_adapater``).
- Some ``PymooProblem`` class attributes are changed:
    - ``optimization_problem`` instead of ``opt_problem``
    - ``normalize_design_space`` instead of ``normalize_ds``
    - ``max_generations`` instead of ``max_gen``

## Version 4.0.3 (September 2025)

### Changed

- The default value of [ScatterParetoPostSettings.points][gemseo_pymoo.post.scatter_pareto_settings.ScatterParetoPostSettings.points]` is `None`.

## Version 4.0.2 (August 2025)

### Added

- Support for NumPy v2.
- Support for Pymoo 0.6.1.5.

## Version 4.0.1 (March 2025)

### Changed

- The ``_new_generation_callback`` method of the class ``PymooProblem`` class no longer
  computes the hypervolume for all the generations when there's a reference point change;
  instead it computes just the necessary generations for the evaluation.

## Version 4.0.0 (November 2024)

### Added

- Support GEMSEO v6.
- Support for Python 3.12.

### Removed

- The function `get_gemseo_opt_problem` is no longer available.

## Version 3.0.0 (March 2024)

### Changed

- The ``MultiObjectiveOptimizationResult`` class was moved to ``gemseo.algos.opt_result_multiobj``.
- The ``MultiObjectiveOptimizationResult.pareto`` was renamed to ``MultiObjectiveOptimizationResult.pareto_front``.
- The ``Pareto`` class was moved to ``gemseo.algos.pareto`` and renamed ``ParetoFront``.
- ``ParetoFront`` is now a dataclass.
- ``ParetoFront.problem`` is now a protected field.
- ``ParetoFront.front`` was renamed to ``ParetoFront.f_optima``.
- ``ParetoFront.set`` was renamed to ``ParetoFront.x_optima``.
- ``ParetoFront.utopia`` was renamed to ``ParetoFront.f_utopia``.
- ``ParetoFront.anti_utopia`` was renamed to ``ParetoFront.f_anti_utopia``.
- ``ParetoFront.anchor_front`` was renamed to ``ParetoFront.f_anchors``.
- ``ParetoFront.anchor_set`` was renamed to ``ParetoFront.x_anchors``.
- ``ParetoFront.min_norm_f`` was renamed to ``ParetoFront.f_utopia_neighbors``.
- ``ParetoFront.min_norm_x`` was renamed to ``ParetoFront.x_utopia_neighbors``.
- ``ParetoFront.min_norm`` was renamed to ``ParetoFront.distance_from_utopia``.
- ``ParetoFront.df_interest`` was renamed and is now a protected field ``ParetoFront._anchors_neighbors``.

## Version 2.0.0 (January 2024)

### Added

- Support for Python 3.10 and 3.11.
- Support for pymoo 0.6.1.

### Changed

- The ``diagram`` option of the ``MultiObjectiveDiagram`` is now called
  ``visualization`` to match Pymoo's naming.
- The ``diagram`` option of the ``MultiObjectiveDiagram`` is no longer a
  string, it must be a Pymoo ``Plot`` instance. This change is due to the
  removal of the visualization factory of the Pymoo API.
- The ``scalar_name`` option of the ``MultiObjectiveDiagram`` is now called
  ``decomposition`` to match Pymoo's naming.
- The ``scalar_name`` option of the ``MultiObjectiveDiagram`` is no longer a
  string, it must be a Pymoo ``Decomposition`` instance. This change is due to
  the removal of the visualization factory of the Pymoo API.
- A ``TypeError`` is now raised when the scalarization function provided with
  the ``decomposition`` option is not an instance of Pymoo's ``Decomposition``.
  In previous versions, a ``ValueError`` was raised.
- ``PymooOpt.EVOLUTIONARY_OPERATORS`` is now a dictionary with strings as keys
  and Pymoo ``Operator`` classes as values.
- Pymoo `0.6.0` removed support for evolutionary operator factories.
  Therefore, the options ``sampling``, ``selection``, ``mutation`` and
  ``crossover`` must now be instantiated by the user and then passed to the
  driver when the problem is executed.

### Removed

- Support for Python 3.8.
- Support for pymoo <0.6.1.
- The ``SCALARIZATION_FUNCTIONS`` class variable was removed from
  ``MultiObjectiveDiagram``.
- The ``EvolutionaryOperatorSimpleOptionsType`` was removed.
- The ``EvolutionaryOperatorOptionsType`` was removed.
- The ``EvolutionaryMixedOperatorTypes`` was removed.

### Fixed

- A typo in the ``Knapsack`` docstring was corrected.

## Version 1.1.3 (October 2023)

Update to GEMSEO 5.1.

## Version 1.1.2 (June 2023)

Update to GEMSEO 5.

## Version 1.1.1 (February 2023)

### Fixed

- The missing json file to validate the post processor options.
- The link to the Genetic Algorithm documentation.

## Version 1.1.0 (October 2022)

### Fixed

- The termination criterion `HyperVolumeToleranceReached` is now also
    taken into account for single-objective problems.

## Version 1.0.0 (July 2022)

First release.
