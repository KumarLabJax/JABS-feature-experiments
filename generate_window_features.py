"""Functions related to generating new window features."""
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import kurtosis
from scipy.stats import skew
from scipy.signal import convolve
from typing import Dict
from feature_filtering import filter_feature_df
import argparse
import sys

fft_bands = [
    [0.1, 1.0],  # Low frequency
    [1.0, 3.0],  # Band 1
    [3.0, 5.0],  # Band 2
    [5.0, 8.0],  # Band 3
    [8.0, 15.0], # High frequency
]


def pad_sliding_window(arr: np.ndarray, window: int, pad_nan: bool = True) -> np.ndarray:
    """Generates a sliding window view of an input array with nan-padding.

    Args:
        arr: 1d array to generate a sliding window
        window: half size of sliding window
        pad_nan: True will pad with nans, False will pad with value at the edge

    Returns:
        a VIEW (do NOT modify) of the input array
    """
    if pad_nan:
        arr_ext = np.concatenate([np.full(window, np.nan), arr, np.full(window, np.nan)])
    else:
        arr_ext = np.concatenate([np.full(window, arr[0]), arr, np.full(window, arr[-1])])
    return np.lib.stride_tricks.sliding_window_view(arr_ext, window_shape=window * 2 + 1)


def append_fft_features_to_file(feature_filename: str, window_size: int = 16):
    """Reads in a feature file and appends fft-based frequency features to the dataframe.

    FFT features are calculated by all base features. New dataframe is written out to the same filename destructively. This will de-duplicate features before writing, but will always calculate all features.

    Args:
        feature_filename: File containing the features to read in.
        window_size: Window size to calculate the features. Vector size is 2*window + 1 such that example is centered.
    """
    input_features = pd.read_csv(feature_filename)
    base_features = filter_feature_df(input_features, 'base', remove_circular=True)

    for cur_base_feature in base_features.keys():
        wave = base_features.loc[:, cur_base_feature].values
        new_features = get_freq_features(wave, window_size=window_size)
        new_features = pd.DataFrame(new_features)
        new_features = new_features.add_suffix(' ' + cur_base_feature)
        input_features = pd.concat([input_features, new_features], axis=1)

    # De-duplicate any columns that may have already been present
    input_features = input_features.iloc[:, ~input_features.columns.duplicated()]
    # Write data out
    input_features.to_csv(feature_filename, index=False)


def get_freq_features(wave, window_size: int = 16, samplerate: int = 30) -> Dict:
    """Generates fft features used in the mouse sleep paper.

    Args:
        wave: Input signal to run the FFT
        window_size: Window size to calculate the stfft
        samplerate: Samplerate of the signal

    Returns:
        Feature dictionary
    """
    # Don't run the filters like in the sleep paper
    # wave = signal.filtfilt(a, b, wave)
    feature_dict = {}

    freqs, ts, Zxx = signal.stft(wave, fs=samplerate, nperseg=window_size * 2 + 1, noverlap=window_size * 2, window='hann', scaling='psd', detrend='linear')
    psd = np.abs(Zxx)

    # Verifying it's working correctly...
    # signal.welch is what we used in the sleep paper
    # import plotnine as p9
    # freqs, psd = signal.welch(wave[:33], fs=samplerate, nperseg=window_size * 2 + 1, detrend='linear')
    # plot_df = pd.DataFrame({'freq': freq, 'welch':psd/np.sum(psd), 'stft':np.abs(Zxx)[:,16]/np.sum(np.abs(Zxx)[:,16])})
    # p9.ggplot(plot_df, p9.aes(x='freq'))+p9.geom_line(p9.aes(y='welch'), color='red')+p9.geom_line(p9.aes(y='stft'), color='blue')

    padded_window_wave = pad_sliding_window(wave, window_size)
    window_masks = ~np.isnan(padded_window_wave)
    for no_data_row in np.where(np.all(window_masks == False, axis=1)):
        window_masks[no_data_row] = 1

    feature_dict['FFT kurtosis'] = kurtosis(padded_window_wave, axis=1, nan_policy='omit')
    feature_dict['FFT kurtosis_psd'] = kurtosis(psd, axis=0, nan_policy='omit')
    feature_dict['FFT skew_psd'] = skew(psd, axis=0, nan_policy='omit')
    for band_idx, band in enumerate(fft_bands):
        idx = np.logical_and(freqs >= band[0], freqs < band[1])
        feature_dict['FFT mean_psd_band_' + str(band_idx)] = np.mean(psd[idx], axis=0)
    feature_dict['FFT sum_psd'] = np.sum(psd, axis=0)
    feature_dict['FFT max_psd'] = np.max(psd, axis=0)
    feature_dict['FFT min_psd'] = np.min(psd, axis=0)
    feature_dict['FFT ave_psd'] = np.average(psd, axis=0)
    feature_dict['FFT std_psd'] = np.std(psd, axis=0)
    feature_dict['FFT ave_signal'] = np.mean(padded_window_wave, axis=1, where=window_masks)
    feature_dict['FFT std_signal'] = np.std(padded_window_wave, axis=1, where=window_masks)
    feature_dict['FFT max_signal'] = np.max(padded_window_wave, axis=1, initial=np.min(wave), where=window_masks)
    feature_dict['FFT min_signal'] = np.min(padded_window_wave, axis=1, initial=np.max(wave), where=window_masks)
    feature_dict['FFT top_freq'] = freqs[np.argmax(psd, axis=0)]
    feature_dict['FFT median_signal'] = np.ma.median(np.ma.array(padded_window_wave, mask=~window_masks), axis=1).filled()
    feature_dict['FFT median_psd'] = np.median(psd, axis=0)
    return feature_dict


def append_jaaba_features_to_file(feature_filename: str, window_size: int = 16):
    """Reads in a feature file and appends JAABA-defined features to the dataframe.

    JAABA features are calculated by all base features. New dataframe is written out to the same filename destructively. This will de-duplicate features before writing, but will always calculate all features.

    Args:
        feature_filename: File containing the features to read in.
        window_size: Window size to calculate the features. Vector size is 2*window + 1 such that example is centered.
    """
    input_features = pd.read_csv(feature_filename)
    base_features = filter_feature_df(input_features, 'base', remove_circular=True)

    for cur_base_feature in base_features.keys():
        features = base_features.loc[:, cur_base_feature].values
        new_features = get_jaaba_features(features, window_size=window_size)
        new_features = pd.DataFrame(new_features)
        new_features = new_features.add_suffix(' ' + cur_base_feature)
        input_features = pd.concat([input_features, new_features], axis=1)

    # De-duplicate any columns that may have already been present
    input_features = input_features.iloc[:, ~input_features.columns.duplicated()]
    # Write data out
    input_features.to_csv(feature_filename, index=False)


def get_jaaba_features(features, window_size=16, num_harmonic=3, change_window_radii=[3, 7]):
    """Generates JAABA-defined features https://jaaba.sourceforge.net/WindowFeatureComputation.html#Types.

    These features all begin with 'JAABA' and are:
    mean, min, max, std, haromonic 1, harmonic 2, harmonic 3, change 3, change 7, diff_neighbor_mean, diff_neighbor_min, diff_neighbor_max, zscore_neighbors
    Does not include histogram as it is not a part of the default template.

    Args:
        features: 1d array of base features to run transformations on
        window_size: Size of window to use for calculating window features. Defaults to 16 for grooming dataset.
        num_harmonic: Number of harmonics for harmonic features. JAABA paper uses time periods of 1, 2, and 3.
        change_window_radii: The values used in the JAABA paper are 3 and 7 for window sizes for the change feature.

    Returns:
        Feature dictionary
    """
    feature_dict = {}
    padded_window_wave = pad_sliding_window(features, window_size)
    # This variable is only used for the histogram feature (not incorporated)
    # padded_window_wave_not_nan = pad_sliding_window(features, window_size, pad_nan=False)
    window_masks = ~np.isnan(padded_window_wave)
    for no_data_row in np.where(np.all(window_masks == False, axis=1)):
        window_masks[no_data_row] = 1

    feature_dict['JAABA mean'] = np.mean(padded_window_wave, axis=1, where=window_masks)
    feature_dict['JAABA min'] = np.min(padded_window_wave, axis=1, initial=np.max(features), where=window_masks)
    feature_dict['JAABA max'] = np.max(padded_window_wave, axis=1, initial=np.min(features), where=window_masks)
    feature_dict['JAABA std'] = np.std(padded_window_wave, axis=1, where=window_masks)
    w = window_size * 2 + 1
    for cur_harmonic in np.arange(num_harmonic) + 1:
        x = np.linspace(0, np.pi * cur_harmonic, w)
        cosine_func = np.cos(x) / w * (cur_harmonic + 1)
        harmonic = convolve(features, cosine_func, mode='same')
        feature_dict[f'JAABA harmonic {cur_harmonic}'] = harmonic

    for radii in change_window_radii:
        # The code uses 1 and 3, but the publication uses 3 and 7. We are going to use 3 and 7.
        radii_window = pad_sliding_window(features, radii)
        radii_masks = ~np.isnan(radii_window)
        radii_means = np.mean(radii_window, axis=1, where=radii_masks)
        mean_window = pad_sliding_window(radii_means, window_size, pad_nan=False)
        change = mean_window[:, -1] - mean_window[:, 0]
        feature_dict[f'JAABA change {radii}'] = change

    feature_dict['JAABA diff_neighbor_mean'] = features - feature_dict['JAABA mean']
    feature_dict['JAABA diff_neighbor_min'] = features - feature_dict['JAABA min']
    feature_dict['JAABA diff_neighbor_max'] = features - feature_dict['JAABA max']
    feature_dict['JAABA zscore_neighbors'] = (features - feature_dict['JAABA mean']) / feature_dict['JAABA std']
    # Put some effort into histogram features but they are only included in JAABA's "more" template. 
    # Unclear if JAABA runs the bin range on all data or just data in window
    # feature_dict['hist'] = np.apply_along_axis(np.histogram, 1, padded_window_wave_not_nan, bins=num_bins, density=True)
    # padding is equal to same for boundaries
    return feature_dict


def main(argv):
    """Main function when run in script format.

    Args:
        argv: script arguments. To get info call this function with "--help".
    """
    parser = argparse.ArgumentParser(description='Writes out window features for a specified file.')
    parser.add_argument('--feature_set', help='Feature set to add', type=str, default=['fft'], choices=['fft', 'jaaba'], nargs='+')
    parser.add_argument('--feature_file', help='Feature file to add features to', type=str, required=True)
    parser.add_argument('--window_size', help='Window size used for the features', default=16)
    args = parser.parse_args()

    if 'fft' in args.feature_set:
        append_fft_features_to_file(args.feature_file)
    elif 'jaaba' in args.feature_set:
        append_jaaba_features_to_file(args.feature_file)


if __name__ == '__main__':
    main(sys.argv[1:])
