"""Functions related to generating new window features."""
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import kurtosis
from scipy.stats import skew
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


def pad_sliding_window(arr: np.ndarray, window: int) -> np.ndarray:
    """Generates a sliding window view of an input array with nan-padding.

    Args:
        arr: 1d array to generate a sliding window
        window: half size of sliding window

    Returns:
        a VIEW (do NOT modify) of the input array
    """
    arr_ext = np.concatenate([np.full(window, np.nan), arr, np.full(window, np.nan)])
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


def main(argv):
    """Main function when run in script format.

    Args:
        argv: script arguments. To get info call this function with "--help".
    """
    parser = argparse.ArgumentParser(description='Writes out window features for a specified file.')
    parser.add_argument('--feature_set', help='Feature set to add', type=str, default=['fft'], choices=['fft'], nargs='+')
    parser.add_argument('--feature_file', help='Feature file to add features to', type=str, required=True)
    parser.add_argument('--window_size', help='Window size used for the features', default=16)
    args = parser.parse_args()

    if 'fft' in args.feature_set:
        append_fft_features_to_file(args.feature_file)


if __name__ == '__main__':
    main(sys.argv[1:])
