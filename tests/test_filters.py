import unittest
from pathlib import Path
import tempfile
import gzip
import shutil
from src.feature_filtering import filter_feature_list, all_feature_set_keys
from src.generate_window_features import append_jaaba_features_to_file
from src.train_utils import TrainingDataset

_TEST_FILE = 'test_jabs_features.h5.gz'
_WINDOW_SETS = [
	'base',
	'jabs',
	'fft',
	'jabs_and_fft',
	'jaaba',
	'all'
]
# Warning: first base set is "base", which removes window
_BASE_SETS = all_feature_set_keys


class TestDataset(unittest.TestCase):
	"""test feature filtering."""

	_tmpdir = None
	_test_data_dir = Path(__file__).parent / 'data'

	@classmethod
	def setUpClass(cls) -> None:
		"""Decompresses the test file into a temporary directory."""
		cls._tmpdir = tempfile.TemporaryDirectory()
		cls._tmpdir_path = Path(cls._tmpdir.name)

		# decompress pose file into tempdir

		with gzip.open(cls._test_data_dir / _TEST_FILE, 'rb') as f_in:
			with open(cls._tmpdir_path / _TEST_FILE.replace('.h5.gz', '.h5'), 'wb') as f_out:
				shutil.copyfileobj(f_in, f_out)

		cls._unzipped_file = cls._tmpdir_path / _TEST_FILE.replace('.h5.gz', '.h5')

	@classmethod
	def tearDownClass(cls) -> None:
		"""Clears the temporary directory."""
		cls._tmpdir.cleanup()

	def test_add_jaaba_features(self):
		"""Tests adding jaaba features (with default parameters) to a training dataset."""
		self._jaaba_file = self._tmpdir_path / 'test_jaaba.h5'
		with open(self._unzipped_file, 'rb') as f_in:
			with open(self._jaaba_file, 'wb') as f_out:
				shutil.copyfileobj(f_in, f_out)

		append_jaaba_features_to_file(self._jaaba_file)

		# Test the combinations of feature subsets
		dataset = TrainingDataset(self._jaaba_file)
		original_features = dataset.features

		for base_set in _BASE_SETS:
			# Skip base set which ignores window
			if base_set == 'base':
				continue

			# Base and circular features scale at different rates for windows
			unfiltered = len(filter_feature_list(original_features, base_set, 'base'))
			unfiltered_nc = len(filter_feature_list(original_features, base_set, 'base', remove_circular=True))
			circular_count = unfiltered - unfiltered_nc

			filtered = len(filter_feature_list(original_features, base_set, 'jaaba'))
			# JAABA features add 13 window features per non-circular base
			# print(f'{base_set}, JAABA: {filtered} == {unfiltered_nc} * 14 + {circular_count} * 1 ({unfiltered_nc * (1 + 13) + circular_count * (1)})')
			assert filtered == unfiltered_nc * (1 + 13) + circular_count * (1)

	def test_filter_default(self):
		"""Tests filters without jaaba features."""
		dataset = TrainingDataset(self._unzipped_file)
		original_features = dataset.features

		for base_set in _BASE_SETS:
			# Skip base set which ignores window
			if base_set == 'base':
				continue

			# Base and circular features scale at different rates for windows
			unfiltered = len(filter_feature_list(original_features, base_set, 'base'))
			unfiltered_nc = len(filter_feature_list(original_features, base_set, 'base', remove_circular=True))
			circular_count = unfiltered - unfiltered_nc

			filtered = len(filter_feature_list(original_features, base_set, 'jabs'))
			# JABS features add 7 window features per non-circular base
			# and 2 window features per circular base
			print(f'{base_set}, JABS: {filtered} == {unfiltered_nc} * 8 + {circular_count} * 3 ({unfiltered_nc * (1 + 7) + circular_count * (1 + 2)})')
			assert filtered == unfiltered_nc * (1 + 7) + circular_count * (1 + 2)

			filtered = len(filter_feature_list(original_features, base_set, 'fft'))
			# FFT features add 14 window features per non-circular base
			assert filtered == unfiltered_nc * (1 + 14) + circular_count * (1)

if __name__ == '__main__':
	unittest.main()
