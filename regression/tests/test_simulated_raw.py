from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_generation.data import save_dill_payload
from data_generation.simulated_raw import (
    build_simulated_collection_from_directory,
    merge_spectrum_collections,
    parse_simulated_spectrum_name,
)


class SimulatedRawBuilderTests(unittest.TestCase):
    def test_parse_simulated_name_extracts_metadata_and_percent_composition(self) -> None:
        metadata = parse_simulated_spectrum_name("Fe0.03191245716421799Cl0.0009206242693805104t2403.352804443728flux1693787614.4742248sim")
        self.assertAlmostEqual(metadata.live_time, 2403.352804443728)
        self.assertAlmostEqual(metadata.flux, 1693787614.4742248)
        self.assertAlmostEqual(metadata.weight, 0.032833081433598504)
        cl_percent, fe_percent = metadata.composition_percent
        self.assertAlmostEqual(cl_percent + fe_percent, 100.0)
        self.assertAlmostEqual(cl_percent, 2.8039527813888677, delta=1e-6)
        self.assertAlmostEqual(fe_percent, 97.19604721861114, delta=1e-6)

    def test_build_collection_from_directory_creates_legacy_spectra(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            sample_path = tmp_dir / "Fe0.2Cl0.1t10flux20sim.txt"
            sample_path.write_text("0 1\n1 3\n2 5\n", encoding="utf-8")

            spectra = build_simulated_collection_from_directory(tmp_dir)

            self.assertEqual(len(spectra), 1)
            spectrum = spectra[0]
            self.assertEqual(spectrum.name, "Fe0.2Cl0.1t10flux20sim")
            self.assertEqual(spectrum.spectrum_type, "simulated")
            np.testing.assert_array_equal(
                spectrum.energy_level["Counts"].to_numpy(dtype=np.float32),
                np.asarray([1.0, 3.0, 5.0], dtype=np.float32),
            )
            np.testing.assert_array_equal(
                spectrum.energy_level["Normalized Counts"].to_numpy(dtype=np.float32),
                np.asarray([1.0, 3.0, 5.0], dtype=np.float32),
            )
            self.assertAlmostEqual(float(spectrum.composition.loc[17, "w%\nel/el"]), 33.333333333333336)
            self.assertAlmostEqual(float(spectrum.composition.loc[26, "w%\nel/el"]), 66.66666666666667)

    def test_merge_spectrum_collections_rejects_duplicate_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            raw_dir = tmp_dir / "raw"
            raw_dir.mkdir()
            sample_path = raw_dir / "Fe0.2Cl0.1t10flux20sim.txt"
            sample_path.write_text("0 1\n1 3\n2 5\n", encoding="utf-8")
            spectra = build_simulated_collection_from_directory(raw_dir)
            first = tmp_dir / "first.dill"
            second = tmp_dir / "second.dill"
            save_dill_payload(first, spectra)
            save_dill_payload(second, spectra)

            with self.assertRaises(ValueError):
                merge_spectrum_collections([first, second])


if __name__ == "__main__":
    unittest.main()
