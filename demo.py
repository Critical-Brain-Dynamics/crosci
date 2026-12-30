# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.

import os
from time import time

import numpy as np
from matplotlib import pyplot as plt

from crosci.biomarkers import (
    DFA,
    Bistability,
    compute_band_biomarkers,
    compute_spectrum_biomarkers,
    fEI,
    get_frequency_bins,
)

# Get the full path of the current script
script_path = os.path.abspath(__file__)
# Get the directory of the current script
script_dir = os.path.dirname(script_path)
# Here I define the crosci path as the parent of the directory that contains demo.
# If you would like to move the demo script to a different path, make sure that crosci_code_path is set to the path
# where crosci is located.


def generate_signal_and_run(runtime="c"):
    print("Running with runtime", runtime)
    # define random signal with specified number of channels to test the code
    # note for that because this is a random signal, most DFA values will be <0.6, and so in these cases
    # fEI will not be computed (it will have a value of NaN)
    # this isgnal can be replaced by any EEG/MEG files. you can load these files using mne (https://mne.tools/stable/index.html)
    # make sure to feed only the signal matrix to the DFA&fEI algorithms
    sampling_frequency = 250
    num_seconds = 180
    num_channels = 128
    signal = np.random.rand(num_channels, num_seconds * sampling_frequency)

    ##################################################################
    ########### 1. BIOMARKER COMPUTATION ON AMPLITUDE ENVELOPE
    # assume we already have amplitude envelope of band-filtered signal
    amplitude_envelope = signal
    DFA_fit_interval_seconds = [5, 30]
    DFA_compute_interval_seconds = [5, 30]
    DFA_overlap = True  # 50% overlap
    (DFA_array, window_sizes, fluctuations, DFA_intercept) = DFA(
        amplitude_envelope,
        sampling_frequency,
        DFA_fit_interval_seconds,
        DFA_compute_interval_seconds,
        overlap=DFA_overlap,
        runtime=runtime,
    )
    fEI_window_size_sec = 5
    fEI_window_overlap = 0.8
    (fEI_outliers_removed, fEI_val, num_outliers, wAmp, wDNF) = fEI(
        amplitude_envelope,
        sampling_frequency,
        fEI_window_size_sec,
        fEI_window_overlap,
        DFA_array,
        runtime=runtime,
    )
    print("DFA array for amplitude envelope", DFA_array)
    print("fEI array for amplitude envelope", fEI_outliers_removed)
    # For measured data, downsample the envelope and trim the edges first;
    # compute_band_biomarkers handles this preprocessing automatically.
    bis, hpp, hls = Bistability(amplitude_envelope)
    print("BiS array for amplitude envelope", bis)
    print("E/I_HPP array for amplitude envelope", hpp)
    print("E+I_HLS array for amplitude envelope", hls)

    ##################################################################
    ########### 2. BIOMARKER COMPUTATION IN ONE FREQUENCY BAND
    # signal will be filtered in specified frequency band
    frequency_range = [8, 16]
    # The defaults include DFA, fEI, and all three bistability biomarkers.
    biomarkers = compute_band_biomarkers(
        signal,
        sampling_frequency,
        frequency_range,
        runtime=runtime,
    )
    DFA_array = biomarkers["DFA"]
    fEI_array = biomarkers["fEI"]
    print("DFA array for frequency range", frequency_range, DFA_array)
    print("fEI array for frequency range", frequency_range, fEI_array)
    for name in ("BiS", "E/I_HPP", "E+I_HLS"):
        print(name, "array for frequency range", frequency_range, biomarkers[name])

    ##################################################################
    ########### 3. BIOMARKER COMPUTATION ACROSS THE FREQUENCY SPECTRUM
    #
    spectrum_range = [1, 45]
    # Compute power, DFA, fEI, and bistability across the spectrum.
    biomarkers = compute_spectrum_biomarkers(
        signal,
        sampling_frequency,
        spectrum_range,
        runtime=runtime,
    )

    # PLOTTING OF RESULTS
    # idx of channel to plot
    chan_to_plot = 0

    # get all the frequency bins for which biomarkers were computed
    frequency_bins = get_frequency_bins(spectrum_range)

    # define the
    x_labels = []
    for i in range(len(frequency_bins)):
        x_labels.append(
            str(round(frequency_bins[i][0], 1))
            + "-"
            + str(round(frequency_bins[i][1], 1))
        )
    x_ticks = np.arange(len(frequency_bins))

    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    labels = {
        "absolute_power_db": "Absolute Power (dB)",
        "relative_power": "Relative Power",
        "DFA": "DFA",
        "fEI": "fEI",
        "BiS": "BiS",
        "E/I_HPP": "E/I_HPP",
        "E+I_HLS": "E+I_HLS (log10 power)",
    }
    # fEI can be NaN for random data when DFA is below its threshold.
    for ax, (name, label) in zip(axes.flat, labels.items()):
        ax.plot(x_ticks, biomarkers[name][chan_to_plot, :])
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(label)
        ax.set_xticks(x_ticks, x_labels, rotation=45)
    axes.flat[-1].set_visible(False)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    start_cpython = time()
    generate_signal_and_run(runtime="c")
    end_cpython = time()

    start_python = time()
    generate_signal_and_run(runtime="python")
    end_python = time()

    print("time cpython runtime", end_cpython - start_cpython)
    print("time python runtime", end_python - start_python)
