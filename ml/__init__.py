"""Training, inference, and model-artifact boundaries.

Feature construction lives in ``ml.features``. The multi-task network
lives in ``ml.model`` and is trained by ``ml.train``. ``ml.inference``
loads those artifacts and scores one visit. ``ml.explain`` turns a
scored visit into contributions, a counterfactual, and a short forecast.
``ml.temporal`` scores attention and trends over prior visits.
``ml.train.incremental_update`` fine-tunes on feedback-confirmed visits.
``ml.federated.simulate_federated_round`` averages synthetic head deltas
without replacing the checkpoint.
Weights and fitted preprocessors are stored under ``ml/artifacts``.
"""
