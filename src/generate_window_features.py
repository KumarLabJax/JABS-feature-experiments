"""Functions related to generating new window features."""
import numpy as np
import h5py
from scipy.signal import convolve
from .feature_filtering import filter_feature_list
import argparse
import sys
import re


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


def append_jaaba_features_to_file(feature_filename: str, window_size: int = 16):
    """Reads in a feature file and appends JAABA-defined features to the dataframe.

    Args:
        feature_filename: File containing the features to read in.
        window_size: Window size to calculate the features. Vector size is 2*window + 1 such that example is centered.

    Notes:
        JAABA features are calculated by all per-frame feature discovered in 
    """
    with h5py.File(feature_filename, 'a') as h5:
        all_features = ['features/per_frame/' + x for x in h5['features/per_frame'].keys()]
        features_to_calculate = filter_feature_list(all_features, 'base', remove_circular=True)
        features_to_calculate = [re.sub('features/per_frame/', '', x) for x in features_to_calculate]
        for cur_feature in features_to_calculate:
            features = h5[f'features/per_frame/{cur_feature}'][...]
            new_features = get_jaaba_features(features, window_size=window_size)
            # Write all the new features to file
            for jaaba_window_key, feature_vector in new_features.items():
                # Adjust the keys to match JABS format
                # window features are '[module] [op] [feature]'
                module_val, feature_val = cur_feature.split(' ', 1)
                feature_key = f'{module_val} {jaaba_window_key} {feature_val}'
                feature_key_withpath = f'features/window/{feature_key}'
                if feature_key_withpath in h5:
                    del h5[feature_key_withpath]
                h5.create_dataset(feature_key_withpath, data=feature_vector)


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

    feature_dict['JAABA_mean'] = np.mean(padded_window_wave, axis=1, where=window_masks)
    feature_dict['JAABA_min'] = np.min(padded_window_wave, axis=1, initial=np.max(features), where=window_masks)
    feature_dict['JAABA_max'] = np.max(padded_window_wave, axis=1, initial=np.min(features), where=window_masks)
    feature_dict['JAABA_std'] = np.std(padded_window_wave, axis=1, where=window_masks)
    w = window_size * 2 + 1
    for cur_harmonic in np.arange(num_harmonic) + 1:
        x = np.linspace(0, np.pi * cur_harmonic, w)
        cosine_func = np.cos(x) / w * (cur_harmonic + 1)
        harmonic = convolve(features, cosine_func, mode='same')
        feature_dict[f'JAABA_harmonic_{cur_harmonic}'] = harmonic

    for radii in change_window_radii:
        # The code uses 1 and 3, but the publication uses 3 and 7. We are going to use 3 and 7.
        radii_window = pad_sliding_window(features, radii)
        radii_masks = ~np.isnan(radii_window)
        radii_means = np.mean(radii_window, axis=1, where=radii_masks)
        mean_window = pad_sliding_window(radii_means, window_size, pad_nan=False)
        change = mean_window[:, -1] - mean_window[:, 0]
        feature_dict[f'JAABA_change_{radii}'] = change

    feature_dict['JAABA_diff_neighbor_mean'] = features - feature_dict['JAABA_mean']
    feature_dict['JAABA_diff_neighbor_min'] = features - feature_dict['JAABA_min']
    feature_dict['JAABA_diff_neighbor_max'] = features - feature_dict['JAABA_max']
    feature_dict['JAABA_zscore_neighbors'] = (features - feature_dict['JAABA_mean']) / feature_dict['JAABA_std']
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
    parser.add_argument('--feature_set', help='Feature set to add', type=str, default=['jaaba'], choices=['jaaba'], nargs='+')
    parser.add_argument('--feature_file', help='Feature file to add features to', type=str, required=True)
    parser.add_argument('--window_size', help='Window size used for the features', default=16)
    args = parser.parse_args()

    if 'jaaba' in args.feature_set:
        append_jaaba_features_to_file(args.feature_file)
    else:
        print('No features to add.')


if __name__ == '__main__':
    main(sys.argv[1:])
