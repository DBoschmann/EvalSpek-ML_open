from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.data import (
    extract_normalized_counts,
    load_spectrum_collection,
    save_dill_payload,
    spectrum_conditioning_vector,
    transform_log1p_inputs,
)
from data_generation.training import DEFAULT_OUTPUTS_DIR, load_model_from_checkpoint, save_json


TRIAL_TAG_PREFIX_RE = re.compile(r"^trial_\d+_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply a trained sim-to-real delta model to simulated spectra and save corrected dill outputs."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a trained data_generation checkpoint.")
    parser.add_argument("--simulated-dill", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument(
        "--output-name-tag",
        type=str,
        default="improved",
        help=(
            "Prefix tag for corrected dill names. Pipeline callers should pass a trial tag such as "
            "trial_0001; the default preserves standalone CLI output names."
        ),
    )
    parser.add_argument("--max-spectra", type=int, default=None)
    return parser.parse_args()


def _base_corrected_stem(stem: str) -> str:
    base_stem = stem
    while True:
        if base_stem.startswith("improved_"):
            base_stem = base_stem[len("improved_") :]
            continue
        trial_match = TRIAL_TAG_PREFIX_RE.match(base_stem)
        if trial_match is not None:
            base_stem = base_stem[trial_match.end() :]
            continue
        break
    if not base_stem:
        raise ValueError(f"Cannot build corrected dill name from empty stem derived from {stem!r}.")
    return base_stem


def corrected_dill_output_path(
    simulated_dill: Path,
    output_dir: Path,
    *,
    output_name_tag: str = "improved",
) -> Path:
    tag = output_name_tag.strip()
    if not tag:
        raise ValueError("Corrected dill output_name_tag must not be empty.")
    if "/" in tag or "\\" in tag:
        raise ValueError(f"Corrected dill output_name_tag must be a file-name tag, got {output_name_tag!r}.")
    return output_dir / f"{tag}_{_base_corrected_stem(simulated_dill.stem)}.dill"


def _apply_prediction_to_spectrum(
    spec: object,
    corrected_counts: np.ndarray,
    *,
    counts_length: int,
    channel_start: int,
    checkpoint_path: Path,
) -> object:
    improved = copy.deepcopy(spec)
    if "Normalized Counts" not in improved.energy_level.columns:
        improved.normalize_counts()

    n = min(counts_length, max(0, len(improved.energy_level) - channel_start))
    target_index = improved.energy_level.index[channel_start : channel_start + n]
    improved.energy_level.loc[target_index, "Normalized Counts"] = corrected_counts[:n]
    if "Counts" in improved.energy_level.columns:
        improved.energy_level.loc[target_index, "Counts"] = corrected_counts[:n]

    improved.total_normalized_counts = float(np.sum(improved.energy_level["Normalized Counts"].to_numpy(dtype=np.float64)))
    if improved.total_normalized_counts > 0:
        improved.energy_level["Normalized Relative Counts"] = (
            improved.energy_level["Normalized Counts"] / improved.total_normalized_counts
        )
    improved.correction_source = str(checkpoint_path)
    improved.correction_kind = "sim_to_real_delta"
    return improved


def _load_correction_context(checkpoint_path: Path) -> dict[str, object]:
    checkpoint_payload, model = load_model_from_checkpoint(checkpoint_path)
    config = checkpoint_payload["config"]
    counts_length = int(config["counts_length"])
    sampling_seed = int(config.get("seed", 0)) if str(config.get("model_type", "")) == "conditional_diffusion_1d" else None
    if sampling_seed is not None:
        torch.manual_seed(sampling_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sampling_seed)
    return {
        "checkpoint_path": checkpoint_path,
        "model": model,
        "counts_length": counts_length,
        "channel_start": int(config.get("channel_start", 0)),
        "channel_stop": int(config.get("channel_stop", counts_length - 1)),
        "conditioning_mode": str(config.get("conditioning_mode", "none")),
        "posthoc_alpha_mode": str(config.get("posthoc_alpha_mode", "global")),
        "alpha_shrinkage": float(checkpoint_payload.get("alpha_shrinkage", 1.0)),
        "input_scaling_stats": checkpoint_payload.get("input_scaling_stats"),
        "sampling_seed": sampling_seed,
    }


def correct_spectrum_collection_with_context(
    spectra: list[object],
    context: dict[str, object],
    *,
    max_spectra: int | None = None,
) -> list[object]:
    checkpoint_path = Path(str(context["checkpoint_path"]))
    model = context["model"]
    counts_length = int(context["counts_length"])
    channel_start = int(context["channel_start"])
    channel_stop = int(context["channel_stop"])
    conditioning_mode = str(context["conditioning_mode"])
    alpha_shrinkage = float(context["alpha_shrinkage"])
    input_scaling_stats = context.get("input_scaling_stats")

    selected_spectra = spectra if max_spectra is None else spectra[: max_spectra]
    corrected_spectra: list[object] = []
    for spec in selected_spectra:
        counts = extract_normalized_counts(
            spec,
            counts_length=counts_length,
            channel_start=channel_start,
            channel_stop=channel_stop,
        )
        sim_log = np.log1p(counts).astype(np.float32, copy=False)
        model_input = transform_log1p_inputs(sim_log[None, :], input_scaling_stats)[0]
        conditioning = spectrum_conditioning_vector(spec, conditioning_mode)
        if hasattr(model, "predict_delta"):
            delta_hat = np.asarray(
                model.predict_delta(
                    model_input[None, :],
                    conditioning[None, :],
                ),
                dtype=np.float32,
            )[0]
        else:
            with torch.no_grad():
                output = model(
                    torch.as_tensor(model_input, dtype=torch.float32).unsqueeze(0),
                    torch.as_tensor(conditioning, dtype=torch.float32).unsqueeze(0),
                )
                if isinstance(output, dict):
                    delta_hat = output["delta_pred"].squeeze(0).cpu().numpy()
                else:
                    delta_hat = output.squeeze(0).cpu().numpy()
        corrected_log = np.clip(sim_log + alpha_shrinkage * delta_hat, 0.0, None)
        corrected_counts = np.clip(np.expm1(corrected_log), 0.0, 1.0e10).astype(np.float32)
        corrected_spectra.append(
            _apply_prediction_to_spectrum(
                spec,
                corrected_counts,
                counts_length=counts_length,
                channel_start=channel_start,
                checkpoint_path=checkpoint_path,
            )
        )
    return corrected_spectra


def correct_spectrum_collection(
    checkpoint_path: Path,
    spectra: list[object],
    *,
    max_spectra: int | None = None,
) -> list[object]:
    context = _load_correction_context(checkpoint_path)
    return correct_spectrum_collection_with_context(spectra, context, max_spectra=max_spectra)


def apply_checkpoint_to_dills(
    checkpoint_path: Path,
    simulated_dills: list[Path],
    *,
    output_dir: Path,
    output_name_tag: str = "improved",
    max_spectra: int | None = None,
) -> dict[str, object]:
    context = _load_correction_context(checkpoint_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    output_paths: set[Path] = set()
    for simulated_dill in simulated_dills:
        output_path = corrected_dill_output_path(
            simulated_dill,
            output_dir,
            output_name_tag=output_name_tag,
        )
        if output_path in output_paths:
            raise ValueError(
                f"Corrected dill output name collision for {simulated_dill}: {output_path}. "
                "Use distinct input stems or a more specific output_name_tag."
            )
        if output_path.resolve() == simulated_dill.resolve():
            raise ValueError(f"Refusing to overwrite input dill with corrected output: {output_path}")
        output_paths.add(output_path)

        spectra = load_spectrum_collection(simulated_dill)
        corrected_spectra = correct_spectrum_collection_with_context(spectra, context, max_spectra=max_spectra)
        save_dill_payload(output_path, corrected_spectra)
        summary_rows.append(
            {
                "input_dill": str(simulated_dill),
                "output_dill": str(output_path),
                "output_name_tag": output_name_tag,
                "n_spectra": len(corrected_spectra),
                "alpha_shrinkage": float(context["alpha_shrinkage"]),
                "posthoc_alpha_mode": str(context["posthoc_alpha_mode"]),
                "input_scaling_stats": context.get("input_scaling_stats"),
                "sampling_seed": context.get("sampling_seed"),
                "channel_start": int(context["channel_start"]),
                "channel_stop": int(context["channel_stop"]),
            }
        )

    summary = {
        "checkpoint": str(checkpoint_path),
        "output_name_tag": output_name_tag,
        "alpha_shrinkage": float(context["alpha_shrinkage"]),
        "posthoc_alpha_mode": str(context["posthoc_alpha_mode"]),
        "input_scaling_stats": context.get("input_scaling_stats"),
        "sampling_seed": context.get("sampling_seed"),
        "channel_start": int(context["channel_start"]),
        "channel_stop": int(context["channel_stop"]),
        "channel_count": int(context["counts_length"]),
        "outputs": summary_rows,
    }
    save_json(output_dir / "correction_summary.json", summary)
    return summary


def main() -> None:
    cli_args = parse_args()
    run_output_dir = cli_args.output_dir / cli_args.checkpoint.parent.name
    apply_checkpoint_to_dills(
        cli_args.checkpoint,
        [Path(path) for path in cli_args.simulated_dill],
        output_dir=run_output_dir,
        output_name_tag=cli_args.output_name_tag,
        max_spectra=cli_args.max_spectra,
    )
    print(f"Correction outputs written to {run_output_dir}")


if __name__ == "__main__":
    main()
