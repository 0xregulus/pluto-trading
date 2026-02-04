from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import Settings
from .ai import IndicatorFeatureSnapshot, PredictionResult
from .controllers import ControllerAction, StrategyPipeline
from .policy import apply_indicator_bias


@dataclass(slots=True)
class SignalEvaluation:
    primary_prediction: Optional[PredictionResult]
    pipeline_predictions: list[tuple[StrategyPipeline, PredictionResult]]
    aggregated_actions: list[tuple[StrategyPipeline, ControllerAction, PredictionResult]]
    weighted_actions: list[tuple[StrategyPipeline, ControllerAction, PredictionResult, float]]
    pipeline_votes: list[dict[str, object]]


def resolve_weighted_actions(
    actions: list[tuple[StrategyPipeline, ControllerAction, PredictionResult]],
) -> list[tuple[StrategyPipeline, ControllerAction, PredictionResult, float]]:
    if not actions:
        return []
    buy_score = 0.0
    sell_score = 0.0
    for pipeline, action, _ in actions:
        power = max(pipeline.weight, 0.0) * max(action.decision.confidence, 0.0)
        if action.decision.action.value == "buy":
            buy_score += power
        elif action.decision.action.value == "sell":
            sell_score += power
    if buy_score == sell_score:
        return []
    winning_direction = "buy" if buy_score > sell_score else "sell"
    aligned = [
        (pipeline, action, prediction)
        for pipeline, action, prediction in actions
        if action.decision.action.value == winning_direction
    ]
    total_power = sum(
        max(pipeline.weight, 0.0) * max(action.decision.confidence, 0.0)
        for pipeline, action, _ in aligned
    )
    if total_power <= 0:
        return []
    return [
        (
            pipeline,
            action,
            prediction,
            (max(pipeline.weight, 0.0) * max(action.decision.confidence, 0.0)) / total_power,
        )
        for pipeline, action, prediction in aligned
    ]


def pipeline_vote_snapshot(
    predictions: list[tuple[StrategyPipeline, PredictionResult]],
    actions: list[tuple[StrategyPipeline, ControllerAction, PredictionResult]],
    weighted: list[tuple[StrategyPipeline, ControllerAction, PredictionResult, float]],
) -> list[dict[str, object]]:
    allocation_map = {pipeline.name: share for pipeline, _, _, share in weighted}
    action_map: dict[str, tuple[ControllerAction, PredictionResult]] = {}
    for pipeline, action, prediction in actions:
        action_map[pipeline.name] = (action, prediction)
    snapshot: list[dict[str, object]] = []
    for pipeline, prediction in predictions:
        entry: dict[str, object] = {
            "name": pipeline.name,
            "weight": float(pipeline.weight),
            "action": "hold",
            "confidence": 0.0,
            "allocation": allocation_map.get(pipeline.name),
            "prediction": prediction.predicted_return,
            "position": float(pipeline.state.position),
            "winning": pipeline.name in allocation_map,
        }
        if pipeline.name in action_map:
            action, action_prediction = action_map[pipeline.name]
            entry["action"] = action.decision.action.value
            entry["confidence"] = float(action.decision.confidence)
            entry["prediction"] = action_prediction.predicted_return
        snapshot.append(entry)
    snapshot.sort(key=lambda row: row["name"])
    return snapshot


def evaluate_trades(
    trades,
    *,
    pipelines: list[StrategyPipeline],
    indicator_context: IndicatorFeatureSnapshot,
    external_indicators,
    settings: Settings,
) -> SignalEvaluation:
    primary_prediction: Optional[PredictionResult] = None
    pipeline_predictions: list[tuple[StrategyPipeline, PredictionResult]] = []
    for pipeline in pipelines:
        pipeline.predictor.ingest(trades, context=indicator_context)
        prediction = pipeline.predictor.last_prediction
        if prediction:
            adjusted = apply_indicator_bias(prediction, external_indicators, settings)
            pipeline_predictions.append((pipeline, adjusted))
            if primary_prediction is None:
                primary_prediction = adjusted

    aggregated_actions: list[tuple[StrategyPipeline, ControllerAction, PredictionResult]] = []
    for pipeline, prediction in pipeline_predictions:
        actions = pipeline.controller.evaluate(prediction, pipeline.state)
        for action in actions:
            action.controller = pipeline.name
            aggregated_actions.append((pipeline, action, prediction))

    weighted_actions = resolve_weighted_actions(aggregated_actions)
    pipeline_votes = pipeline_vote_snapshot(
        pipeline_predictions,
        aggregated_actions,
        weighted_actions,
    )
    return SignalEvaluation(
        primary_prediction=primary_prediction,
        pipeline_predictions=pipeline_predictions,
        aggregated_actions=aggregated_actions,
        weighted_actions=weighted_actions,
        pipeline_votes=pipeline_votes,
    )
