# crosci: biomarkers of Critical Oscillations

Collection of biomarkers for estimating criticality of neuronal oscillations:

- detrended fluctuation analysis (DFA), as implemented in [1]
- fE/I, a non-invasive estimate of E/I ratio [2]
- bistability: BiS, E/I_HPP, and E+I_HLS

The spectral ranges for computation of DFA and fE/I have been optimized in [3]

To reference, please cite the following papers:

1. Hardstone, Richard, et al. "Detrended fluctuation analysis: a scale-free view on neuronal oscillations." Frontiers in physiology 3 (2012): 450.
2. Bruining, Hilgo, et al. "Measurement of excitation-inhibition ratio in autism spectrum disorder using critical brain dynamics." Scientific reports 10.1 (2020): 9195.
3. Diachenko, Marina, et al. "Functional excitation-inhibition ratio indicates near-critical oscillations across frequencies." Imaging Neuroscience 2 (2024): 1-17.

## Running

The demo script (demo.py) exemplifies how DFA, fEI, power, and bistability biomarkers are computed for randomly generated data. It includes amplitude-envelope, single-band, and spectrum examples, and plots all seven spectral outputs. You can use it as a starting point for your own data.

### Bistability biomarkers

Request any of `BiS`, `E/I_HPP`, and `E+I_HLS` through the existing band or spectrum functions. All three are included in both functions' default outputs. When selecting biomarkers explicitly, requesting any one computes all three internally using a shared fit, but only the requested results are returned.

```python
from crosci.biomarkers import compute_band_biomarkers, compute_spectrum_biomarkers

# signal has shape (n_channels, n_times), sampling_frequency is in Hz.
names = ["BiS", "E/I_HPP", "E+I_HLS"]
band = compute_band_biomarkers(
    signal, sampling_frequency, [8, 16], biomarkers_to_compute=names,
)
spectrum = compute_spectrum_biomarkers(
    signal, sampling_frequency, [1, 45], biomarkers_to_compute=names,
)
# band["BiS"] has shape (n_channels,).
# spectrum["BiS"] has shape (n_channels, n_frequency_bins).
```

The three biomarkers share a biexponential fit to normalized envelope power:

- `BiS`: log10 of the BIC improvement over a single exponential, with likelihoods normalized to 100000 samples. Returns zero when the improvement is nonpositive.
- `E/I_HPP`: mixture weight of the lower-rate (higher-power) exponential component.
- `E+I_HLS`: distance between the two component peaks in log10-power units.

Preprocessing consists of: bandpass filter, compute the amplitude envelope, downsample to the nearest multiple of 10 Hz to five times the upper band frequency (only when below the original sampling frequency), trim one second from both ends, square, and divide by each channel's median power. Recordings must be longer than two seconds after resampling. `bin_num=200` controls log-power histogram bins for peak separation. `bad_idxes` marks channels whose results should be NaN. The `runtime` option affects DFA/fEI only; bistability uses SciPy.

For an already preprocessed amplitude envelope, use `Bistability(amplitude_envelope, bin_num=200, bad_idxes=())` from `crosci.biomarkers`. It returns `(bis, hpp, hls)`, each of shape `(n_channels,)`, and performs squaring and median normalization internally. Nonfinite and nonpositive normalized power samples are excluded. Fewer than ten valid samples give `(0, NaN, NaN)`; an unsuccessful optimizer falls back to the initial single-exponential fit.

## Building

We use uv and setuptools to build this package. As we also use Cyhton to improve performance you will need to have clang installed on your system

To build go into the source directory and do

```bash
uv build
```

This will both build a SDist and a wheel of the package for your machine.

### Note

Crosci is also dependent on openmp, with is missing on modern MacOS clang version Apple ships. For the build to be succesfull you will need to install libomp as shown below:

```zsh
brew install libomp
```
