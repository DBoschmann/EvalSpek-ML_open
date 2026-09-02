from __future__ import annotations

from pathlib import Path

from examples.generate_synthetic_example import write_example
from examples.reference_workflow import _read_json, run_inference, train_reference_model


def test_reference_workflow_trains_loads_and_infers(tmp_path: Path) -> None:
    input_path = write_example(tmp_path / "spectra.csv", samples=8, channels=16, seed=7)
    config = _read_json(Path("configs/examples/autoencoder_cpu.json"))
    config["training"]["epochs"] = 2
    config["model"] = {"hidden_dim": 8, "latent_dim": 4, "depth": 1}
    checkpoint_path = tmp_path / "model.pt"

    train_reference_model(
        config=config,
        input_path=input_path,
        checkpoint_path=checkpoint_path,
        device=__import__("torch").device("cpu"),
        overwrite=False,
    )
    result = run_inference(
        input_path=input_path,
        checkpoint_path=checkpoint_path,
        output_dir=tmp_path / "output",
        device=__import__("torch").device("cpu"),
    )

    assert result["status"] == "ok"
    assert result["samples"] == 8
    assert (tmp_path / "output" / "predictions.csv").is_file()
    assert (tmp_path / "output" / "summary.json").is_file()
