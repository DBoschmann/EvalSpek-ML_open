from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GatingDecision:
    decision: str
    use_improved_simulated: bool
    use_original_simulated: bool
    rationale: list[str]
    metrics: dict[str, float | None]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _best_accuracy(report: dict[str, object]) -> float | None:
    if not report:
        return None
    return float(report.get("best_accuracy", 0.0))


def decide_pretraining_source(
    *,
    paired_correction_metrics: dict[str, float],
    domain_gap_report: dict[str, object],
    downstream_validation_mse: dict[str, float] | None = None,
    min_relative_mse_improvement: float = 0.01,
    min_domain_accuracy_drop: float = 0.02,
    min_downstream_gain: float = 0.0,
) -> GatingDecision:
    corrected_rel_gain = float(paired_correction_metrics.get("relative_mse_improvement", 0.0))
    corrected_linf_gain = float(paired_correction_metrics.get("relative_linf_improvement", 0.0))
    real_vs_sim_acc = _best_accuracy(domain_gap_report.get("real_vs_simulated", {}))
    real_vs_improved_acc = _best_accuracy(domain_gap_report.get("real_vs_improved_simulated", {}))
    domain_gap_drop = None
    if real_vs_sim_acc is not None and real_vs_improved_acc is not None:
        domain_gap_drop = real_vs_sim_acc - real_vs_improved_acc

    rationale: list[str] = []
    improved_supported = corrected_rel_gain >= min_relative_mse_improvement or corrected_linf_gain >= min_relative_mse_improvement
    if improved_supported:
        rationale.append("paired correction improves spectral error")
    if domain_gap_drop is not None and domain_gap_drop >= min_domain_accuracy_drop:
        improved_supported = True
        rationale.append("domain classifier becomes weaker against improved simulated data")

    downstream_gain = None
    if downstream_validation_mse is not None:
        base_mse = float(downstream_validation_mse.get("original_simulated", downstream_validation_mse.get("real_only", 0.0)))
        improved_mse = float(downstream_validation_mse.get("improved_simulated", base_mse))
        downstream_gain = base_mse - improved_mse
        if downstream_gain > min_downstream_gain:
            improved_supported = True
            rationale.append("downstream validation MSE improves with improved simulated data")

    if improved_supported:
        return GatingDecision(
            decision="use_improved_simulated",
            use_improved_simulated=True,
            use_original_simulated=False,
            rationale=rationale or ["improved simulated data satisfies gating thresholds"],
            metrics={
                "relative_mse_improvement": corrected_rel_gain,
                "relative_linf_improvement": corrected_linf_gain,
                "domain_gap_accuracy_drop": domain_gap_drop,
                "downstream_validation_mse_gain": downstream_gain,
            },
        )

    if downstream_validation_mse is not None and "original_simulated" in downstream_validation_mse:
        rationale.append("improved simulated data does not satisfy gating thresholds")
        rationale.append("fall back to original simulated data")
        return GatingDecision(
            decision="use_original_simulated",
            use_improved_simulated=False,
            use_original_simulated=True,
            rationale=rationale,
            metrics={
                "relative_mse_improvement": corrected_rel_gain,
                "relative_linf_improvement": corrected_linf_gain,
                "domain_gap_accuracy_drop": domain_gap_drop,
                "downstream_validation_mse_gain": downstream_gain,
            },
        )

    return GatingDecision(
        decision="use_neither",
        use_improved_simulated=False,
        use_original_simulated=False,
        rationale=["neither improved nor original simulated data is justified by the available metrics"],
        metrics={
            "relative_mse_improvement": corrected_rel_gain,
            "relative_linf_improvement": corrected_linf_gain,
            "domain_gap_accuracy_drop": domain_gap_drop,
            "downstream_validation_mse_gain": downstream_gain,
        },
    )
