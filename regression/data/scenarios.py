from __future__ import annotations

from dataclasses import dataclass

from regression.data.dataset_registry import DatasetRegistry
from regression.data.dataset_specs import DatasetSpec


REGRESSION_ONLY_ALGORITHMS = (
    "ridge",
    "random_forest",
    "svm",
    "xgboost",
    "mlp_regressor",
    "cnn_regressor",
    "transformer_regressor",
)

REGRESSION_AND_RECONSTRUCTION_ALGORITHMS = (
    "mlp_ae",
    "cnn_ae",
    "transformer_ae",
    "mlp_vae",
    "cnn_vae",
    "transformer_vae",
    "dual_head_split_latent",
    "dual_head_split_latent_v2_base",
    "dual_head_split_latent_v2_independence",
    "dual_head_split_latent_v2_warmstart",
    "dual_head_split_latent_v2_peak_routing",
    "dual_head_split_latent_v2_adaptive_weight",
    "dual_head_constrained_additive",
    "dual_head_mlp_free_ae",
    "dual_head_mlp_free_vae",
)


@dataclass(frozen=True)
class RegressionScenario:
    name: str
    description: str
    pretraining_dataset: str | None
    mixed_training_dataset: str | None
    finetuning_dataset: str
    validation_dataset: str
    test_dataset: str
    validation_test_policy: str


@dataclass(frozen=True)
class ResolvedRegressionScenario:
    scenario: RegressionScenario
    pretraining_dataset: DatasetSpec | None
    mixed_training_dataset: DatasetSpec | None
    finetuning_dataset: DatasetSpec
    validation_dataset: DatasetSpec
    test_dataset: DatasetSpec


def default_regression_scenarios() -> tuple[RegressionScenario, ...]:
    return (
        RegressionScenario(
            name="real_only",
            description="Train only on real data. Validation and test remain on held-out real data.",
            pretraining_dataset=None,
            mixed_training_dataset=None,
            finetuning_dataset="real_main",
            validation_dataset="real_main",
            test_dataset="real_main",
            validation_test_policy="split real_main into train/validation/test; no simulated pretraining.",
        ),
        RegressionScenario(
            name="simulated_pretrain_real_finetune",
            description=(
                "Pretrain on original simulated spectra, then finetune on real data. "
                "Validation and test remain on held-out real data."
            ),
            pretraining_dataset="simulated_v2",
            mixed_training_dataset=None,
            finetuning_dataset="real_main",
            validation_dataset="real_main",
            test_dataset="real_main",
            validation_test_policy=(
                "Use simulated_v2 only for pretraining. Split real_main into train/validation/test for "
                "finetuning, model selection, and final evaluation."
            ),
        ),
        RegressionScenario(
            name="improved_simulated_pretrain_real_finetune",
            description=(
                "Pretrain on improved simulated spectra, then finetune on real data. "
                "Validation and test remain on held-out real data."
            ),
            pretraining_dataset="improved_simulated_residual_vae_v2",
            mixed_training_dataset=None,
            finetuning_dataset="real_main",
            validation_dataset="real_main",
            test_dataset="real_main",
            validation_test_policy=(
                "Use improved_simulated_residual_vae_v2 only for pretraining. Split real_main into train/validation/test "
                "for finetuning, model selection, and final evaluation."
            ),
        ),
        RegressionScenario(
            name="improved_simulated_mixed_real_train",
            description=(
                "Do not pretrain. Instead, mix improved simulated spectra directly into the real-data training split. "
                "Validation and test remain on held-out real data."
            ),
            pretraining_dataset=None,
            mixed_training_dataset="improved_simulated_residual_vae_v2",
            finetuning_dataset="real_main",
            validation_dataset="real_main",
            test_dataset="real_main",
            validation_test_policy=(
                "Split real_main into train/validation/test. Augment only the train split with all of "
                "improved_simulated_residual_vae_v2. Validation and test remain real-only."
            ),
        ),
        RegressionScenario(
            name="improved_simulated_v2_plus_v3_pretrain_real_finetune",
            description=(
                "Pretrain on the combined improved simulated spectra from v2 and v3, then finetune on real data. "
                "Validation and test remain on held-out real data."
            ),
            pretraining_dataset="improved_simulated_v2_plus_v3",
            mixed_training_dataset=None,
            finetuning_dataset="real_main",
            validation_dataset="real_main",
            test_dataset="real_main",
            validation_test_policy=(
                "Use improved_simulated_v2_plus_v3 only for pretraining. Split real_main into train/validation/test "
                "for finetuning, model selection, and final evaluation."
            ),
        ),
        RegressionScenario(
            name="improved_simulated_v2_plus_v3_mixed_real_train",
            description=(
                "Do not pretrain. Instead, mix the combined improved simulated spectra from v2 and v3 directly into "
                "the real-data training split. Validation and test remain on held-out real data."
            ),
            pretraining_dataset=None,
            mixed_training_dataset="improved_simulated_v2_plus_v3",
            finetuning_dataset="real_main",
            validation_dataset="real_main",
            test_dataset="real_main",
            validation_test_policy=(
                "Split real_main into train/validation/test. Augment only the train split with all of "
                "improved_simulated_v2_plus_v3. Validation and test remain real-only."
            ),
        ),
    )


def scenario_map() -> dict[str, RegressionScenario]:
    return {scenario.name: scenario for scenario in default_regression_scenarios()}


def resolve_scenario(name: str, *, registry: DatasetRegistry | None = None) -> ResolvedRegressionScenario:
    scenarios = scenario_map()
    if name not in scenarios:
        raise KeyError(f"Unknown regression scenario '{name}'. Expected one of {sorted(scenarios)}.")

    selected = scenarios[name]
    active_registry = registry or DatasetRegistry()
    pretraining_dataset = active_registry.get(selected.pretraining_dataset) if selected.pretraining_dataset else None
    mixed_training_dataset = active_registry.get(selected.mixed_training_dataset) if selected.mixed_training_dataset else None
    return ResolvedRegressionScenario(
        scenario=selected,
        pretraining_dataset=pretraining_dataset,
        mixed_training_dataset=mixed_training_dataset,
        finetuning_dataset=active_registry.get(selected.finetuning_dataset),
        validation_dataset=active_registry.get(selected.validation_dataset),
        test_dataset=active_registry.get(selected.test_dataset),
    )


def available_algorithm_groups() -> dict[str, tuple[str, ...]]:
    return {
        "regression_only": REGRESSION_ONLY_ALGORITHMS,
        "regression_plus_reconstruction": REGRESSION_AND_RECONSTRUCTION_ALGORITHMS,
    }
