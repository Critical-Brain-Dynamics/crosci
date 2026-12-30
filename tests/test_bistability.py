# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mne
import numpy as np
from scipy.optimize import minimize

from crosci.biomarkers import (
    Bistability,
    compute_band_biomarkers,
    compute_spectrum_biomarkers,
    get_frequency_bins,
)

NAMES = ("BiS", "E/I_HPP", "E+I_HLS")


class BistabilityTests(unittest.TestCase):
    def test_default_outputs(self):
        signal = np.random.default_rng(15).normal(size=(2, 12000))
        band = compute_band_biomarkers(signal, 200, [8, 16])
        self.assertEqual(set(band), {"DFA", "fEI", *NAMES})
        for values in band.values():
            self.assertEqual(values.shape, (2,))
        spectrum = compute_spectrum_biomarkers(signal, 200, [8, 20])
        self.assertEqual(
            set(spectrum), {"absolute_power_db", "relative_power", "DFA", "fEI", *NAMES}
        )
        for values in spectrum.values():
            self.assertEqual(values.shape, (2, len(get_frequency_bins([8, 20]))))

    def test_single_metric_returns_only_requested_result_with_one_shared_fit(self):
        signal = np.random.default_rng(16).normal(size=(1, 3000))
        for function, frequency_range, num_fits in (
            (compute_band_biomarkers, [8, 16], 1),
            (compute_spectrum_biomarkers, [8, 20], len(get_frequency_bins([8, 20]))),
        ):
            full = function(signal, 200, frequency_range, biomarkers_to_compute=NAMES)
            for name in NAMES:
                with self.subTest(function=function.__name__, biomarker=name):
                    with patch("crosci.biomarkers.minimize", wraps=minimize) as fit:
                        selected = function(
                            signal, 200, frequency_range, biomarkers_to_compute=[name]
                        )
                    self.assertEqual(set(selected), {name})
                    self.assertEqual(fit.call_count, num_fits)
                    np.testing.assert_allclose(selected[name], full[name])

    def test_reference_values_and_amplitude_scaling(self):
        rng = np.random.default_rng(42)
        power = np.concatenate(
            [
                rng.exponential(0.2, 7000),
                rng.exponential(8.0, 3000),
            ]
        )
        # Regression values for a mixture of two exponential power distributions.
        expected = (5.282917102942981, 0.2998929099858758, 1.616485188195336)
        envelope = np.sqrt(power)[None, :]
        actual = np.asarray(Bistability(envelope))[:, 0]
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(
            Bistability(envelope * 1e-6),
            Bistability(envelope),
            rtol=1e-7,
            atol=1e-7,
        )

    def test_insufficient_samples_and_bad_channels(self):
        envelope = np.zeros((3, 20))
        envelope[1, :5] = [1, 2, 3, np.nan, np.inf]
        actual = np.asarray(Bistability(envelope, bad_idxes=[2]))
        np.testing.assert_equal(actual[0, :2], [0, 0])
        self.assertTrue(np.isnan(actual[1:, :2]).all())
        self.assertTrue(np.isnan(actual[:, 2]).all())
        np.testing.assert_equal(
            Bistability(np.empty((1, 0))), [[0], [np.nan], [np.nan]]
        )

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Bistability(np.ones(20))
        for bins in (0, 1, 2.5, True):
            with self.subTest(bin_num=bins), self.assertRaises(ValueError):
                Bistability(np.ones((1, 20)), bin_num=bins)

    def test_failed_optimizer_uses_single_exponential_fallback(self):
        with patch(
            "crosci.biomarkers.minimize", return_value=SimpleNamespace(success=False)
        ):
            actual = np.asarray(Bistability(np.sqrt(np.arange(1, 101))[None, :]))[:, 0]
        np.testing.assert_allclose(actual, [0, 0.5, 0], atol=1e-10)

    def test_band_matches_explicit_preprocessing(self):
        rng = np.random.default_rng(7)
        # Exercise both downsampling and keeping the original sample rate.
        for band in ([8, 16], [30, 45]):
            with self.subTest(band=band):
                signal = rng.normal(size=(2, 3000))
                raw = mne.io.RawArray(
                    signal.copy(), mne.create_info(2, 200, "eeg"), verbose=False
                )
                raw.filter(
                    *band,
                    fir_window="hamming",
                    fir_design="firwin",
                    phase="zero",
                    pad="reflect_limited",
                    verbose=False,
                )
                raw.apply_hilbert(envelope=True, verbose=False)
                target = int(round(band[1] * 5 / 10) * 10)
                if target < 200:
                    raw.resample(target, verbose=False)
                raw.crop(tmin=1, tmax=raw.times[-1] - 1, include_tmax=True)
                expected = Bistability(raw.get_data(), bin_num=80, bad_idxes=[1])
                with patch(
                    "crosci.biomarkers.DFA",
                    side_effect=AssertionError("Unexpected DFA"),
                ):
                    actual = compute_band_biomarkers(
                        signal,
                        200.0,
                        band,
                        biomarkers_to_compute=NAMES,
                        bin_num=80,
                        bad_idxes=[1],
                    )
                self.assertEqual(set(actual), set(NAMES))
                for name, values in zip(NAMES, expected):
                    self.assertEqual(actual[name].shape, (2,))
                    np.testing.assert_allclose(
                        actual[name], values, rtol=1e-7, atol=1e-7
                    )

    def test_spectrum_selection_and_band_consistency(self):
        signal = np.random.default_rng(9).normal(size=(2, 3000))
        selected = ("BiS", "E+I_HLS")
        spectrum = compute_spectrum_biomarkers(
            signal,
            200,
            [8, 20],
            biomarkers_to_compute=selected,
            bad_idxes=[1],
            bin_num=64,
        )
        bands = get_frequency_bins([8, 20])
        self.assertEqual(set(spectrum), set(selected))
        for i, band in enumerate(bands):
            actual = compute_band_biomarkers(
                signal,
                200,
                band,
                biomarkers_to_compute=selected,
                bad_idxes=[1],
                bin_num=64,
            )
            for name in selected:
                self.assertEqual(spectrum[name].shape, (2, len(bands)))
                np.testing.assert_allclose(spectrum[name][:, i], actual[name])
                self.assertTrue(np.isnan(spectrum[name][1]).all())

    def test_existing_outputs_unchanged_when_bistability_added(self):
        signal = np.random.default_rng(12).normal(size=(2, 12000))
        for runtime in ("c", "python"):
            with self.subTest(runtime=runtime):
                original = compute_band_biomarkers(
                    signal,
                    200,
                    [8, 16],
                    runtime=runtime,
                    biomarkers_to_compute=("DFA", "fEI"),
                )
                combined = compute_band_biomarkers(
                    signal,
                    200,
                    [8, 16],
                    runtime=runtime,
                    biomarkers_to_compute=("DFA", "fEI") + NAMES,
                )
                self.assertEqual(set(original), {"DFA", "fEI"})
                for name in original:
                    np.testing.assert_allclose(combined[name], original[name])
        power = compute_spectrum_biomarkers(
            signal, 200, [8, 20], biomarkers_to_compute=["absolute_power_db"]
        )
        combined = compute_spectrum_biomarkers(
            signal, 200, [8, 20], biomarkers_to_compute=["absolute_power_db", "BiS"]
        )
        np.testing.assert_allclose(
            combined["absolute_power_db"], power["absolute_power_db"]
        )

    def test_short_recording_error(self):
        with self.assertRaisesRegex(ValueError, "more than two seconds"):
            compute_band_biomarkers(
                np.ones((1, 200)), 200, [30, 45], biomarkers_to_compute=NAMES
            )


if __name__ == "__main__":
    unittest.main()
