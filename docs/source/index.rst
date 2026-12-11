petrou
======

A modular Python library for image thresholding and segmentation
optimization: entropy-based and variance-based bi-level/multi-level
thresholding criteria, paired with a family of general-purpose
optimizers (exhaustive, simulated annealing, PSO, PSO with Levy flight,
Harris Hawks, differential evolution), plus segmentation evaluation metrics.

Install::

   pip install petrou

Import everything from the top level — no need to touch submodules for
day-to-day use::

   from petrou import (
       SearchSpace,
       find_otsu_threshold, find_tsallis_threshold, find_masi_threshold, find_ncut_threshold,
       multilevel_otsu, multilevel_tsallis, multilevel_masi,
       PSO, InertiaRegistry, simulated_annealing, exhaustive_search,
       jaccard_index, dice_coefficient,
   )

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/thresholding
   api/objectives
   api/optimization
   api/metrics
   api/analysis
   api/exceptions
