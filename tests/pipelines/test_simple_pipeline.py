#!/usr/bin/env python
# -*- coding: utf-8 -*-
# License: BSD-3 (https://tldrlegal.com/license/bsd-3-clause-license-(revised))
# Copyright (c) 2016-2021, Cabral, Juan; Luczywo, Nadia
# Copyright (c) 2022-2025 QuatroPe
# All rights reserved.

# =============================================================================
# DOCS
# =============================================================================

"""test for skcriteria.pipelines"""

# =============================================================================
# IMPORTS
# =============================================================================

import pytest

from skcriteria import mkdm, pipelines
from skcriteria.agg.simus import SIMUS
from skcriteria.agg.topsis import TOPSIS
from skcriteria.preprocessing.invert_objectives import InvertMinimize
from skcriteria.preprocessing.scalers import StandarScaler
from skcriteria.preprocessing.weighters import CRITIC

# =============================================================================
# TESTS
# =============================================================================


def test_pipeline_mkpipe(decision_matrix):
    dm = decision_matrix(seed=42)

    steps = [
        InvertMinimize(),
        StandarScaler(target="matrix"),
        CRITIC(correlation="spearman"),
        CRITIC(),
        TOPSIS(),
    ]

    expected = dm
    for step in steps[:-1]:
        expected = step.transform(expected)
    expected = steps[-1].evaluate(expected)

    pipe = pipelines.mkpipe(*steps)
    result = pipe.evaluate(dm)

    assert result.values_equals(expected)
    assert len(pipe) == len(steps)
    assert steps == [s for _, s in pipe.steps]
    for s in pipe.named_steps.values():
        assert s in steps


def test_pipeline_slicing():
    steps = [
        InvertMinimize(),
        StandarScaler(target="matrix"),
        CRITIC(correlation="spearman"),
        CRITIC(),
        TOPSIS(),
    ]

    pipe = pipelines.mkpipe(*steps)

    for idx, step in enumerate(steps):
        assert pipe[idx] == step

    for name, step in pipe.named_steps.items():
        assert pipe[name] == step

    assert [s for _, s in pipe[2:].steps] == steps[2:]

    with pytest.raises(ValueError):
        pipe[::2]

    with pytest.raises(KeyError):
        pipe[None]


def test_pipeline_not_transformer_fail():
    steps = [TOPSIS(), TOPSIS()]
    with pytest.raises(TypeError):
        pipelines.mkpipe(*steps)


def test_pipeline_not_dmaker_fail():
    steps = [CRITIC(), CRITIC()]
    with pytest.raises(TypeError):
        pipelines.mkpipe(*steps)


def test_pipeline_not_steps():
    steps = []
    with pytest.raises(ValueError):
        pipelines.mkpipe(*steps)


def test_pipeline_name_not_str():
    with pytest.raises(TypeError):
        pipelines.SKCPipeline(steps=[(..., CRITIC()), ("final", TOPSIS())])
    with pytest.raises(TypeError):
        pipelines.SKCPipeline(steps=[("first", CRITIC()), (..., TOPSIS())])


def test_pipeline_evaluate_params_from_transformers(decision_matrix):
    dm = decision_matrix(seed=42)

    class ParameterStep:
        def __init__(self, params):
            self.params = params

        def transform(self, dm):
            return dm, self.params

    class DecisionMaker:
        def evaluate(self, dm, **kwargs):
            return dm, kwargs

    first = {"b": 1, "mode": "first"}
    last = {"b": 2}
    pipe = pipelines.mkpipe(
        ParameterStep(first),
        InvertMinimize(),
        ParameterStep(last),
        DecisionMaker(),
    )
    actual_dm, actual_params = pipe.evaluate(dm)
    transformed, params = pipe.transform_with_params(dm)
    assert transformed.equals(InvertMinimize().transform(dm))
    assert pipe.transform(dm).equals(transformed)
    assert actual_dm.equals(transformed)
    assert actual_params == params == {"b": 2, "mode": "first"}
    params["mode"] = "changed"
    assert pipe.evaluate(dm)[1] == {"b": 2, "mode": "first"}
    assert first == {"b": 1, "mode": "first"}
    assert last == {"b": 2}


def test_pipeline_add_evaluate_params(decision_matrix):
    dm = decision_matrix(seed=42)
    options = {"mode": ["initial"]}

    def compute(dm, params):
        params["mode"].append("computed")
        return {"alternatives": len(dm.alternatives)}

    class DecisionMaker:
        def evaluate(self, dm, **kwargs):
            return kwargs

    injector = pipelines.AddEvaluateParams(options, postprocessing=compute)
    pipe = pipelines.mkpipe(InvertMinimize(), injector, DecisionMaker())
    expected = {
        "mode": ["initial", "computed"],
        "alternatives": len(dm.alternatives),
    }
    assert pipe.evaluate(dm) == expected
    assert pipe.evaluate(dm) == expected
    assert options == {"mode": ["initial"]}
    assert injector.get_parameters()["evaluate_params"] == options


def test_pipeline_injects_simus_b():
    dm = mkdm(
        matrix=[
            [250, 120, 20, 800],
            [130, 200, 40, 1000],
            [350, 340, 15, 600],
        ],
        objectives=[max, max, min, max],
    )
    b = [None, 500, None, None]
    decision_maker = SIMUS()
    expected = decision_maker.evaluate(dm, b=b)
    pipe = pipelines.mkpipe(
        pipelines.AddEvaluateParams({"b": b}),
        decision_maker,
    )
    result = pipe.evaluate(dm)
    assert result.values_equals(expected)
    assert list(result.e_.b) == b
    assert pipe.transform(dm).equals(dm)


def test_pipeline_evaluate_preserves_legacy_transform_override(
    decision_matrix,
):
    dm = decision_matrix(seed=42)

    class Identity:
        def transform(self, dm):
            return dm

    class DecisionMaker:
        def evaluate(self, dm):
            return dm

    class LegacyPipeline(pipelines.SKCPipeline):
        def transform(self, dm):
            return InvertMinimize().transform(super().transform(dm))

    pipe = LegacyPipeline(
        [("identity", Identity()), ("decision", DecisionMaker())]
    )
    expected = InvertMinimize().transform(dm)
    assert pipe.evaluate(dm).equals(expected)


def test_pipeline_subclass_can_opt_in_to_new_transform_hook(decision_matrix):
    dm = decision_matrix(seed=42)

    class DecisionMaker:
        def evaluate(self, dm, **kwargs):
            return dm, kwargs

    class ParameterPipeline(pipelines.SKCPipeline):
        def transform(self, dm):
            return super().transform(dm)

        def transform_with_params(self, dm):
            transformed, params = super().transform_with_params(dm)
            return transformed, {**params, "from_subclass": True}

    pipe = ParameterPipeline(
        [
            ("parameters", pipelines.AddEvaluateParams({"mode": "static"})),
            ("decision", DecisionMaker()),
        ]
    )
    actual, params = pipe.evaluate(dm)
    assert actual.equals(dm)
    assert params == {"mode": "static", "from_subclass": True}
