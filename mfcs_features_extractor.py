import os
import pandas as pd
import scipy
import numpy as np

from feature_extractor_utils import extract_mfcc
from functionals_feature_compute import compute_functionals_for_concatenated_features

KAGGLE_DATA = f'/home/andrei/.cache/kagglehub/competitions/unibuc-speech-mask'
TRAIN_PATH = f'{KAGGLE_DATA}/train/train'
VALIDATION_PATH = f'{KAGGLE_DATA}/validation/validation'

TRAIN_FILTER_BANKS_OUTPUT = 'features/train/filter_bank.npy'
TRAIN_MFCC_OUTPUT = 'features/train/mfcc.npy'
TRAIN_DELTAS_OUTPUT = 'features/train/deltas.npy'
TRAIN_DELTA_DELTAS_OUTPUT = 'features/train/delta_deltas.npy'
TRAIN_CONCATENATED_OUTPUT = 'features/train/concatenated_features.npy'
TRAIN_FUNCTIONALS_OUTPUT = 'features/train/functionals.npy'

VALID_FILTER_BANKS_OUTPUT = 'features/validation/filter_bank.npy'
VALID_MFCC_OUTPUT = 'features/validation/mfcc.npy'
VALID_DELTAS_OUTPUT = 'features/validation/deltas.npy'
VALID_DELTA_DELTAS_OUTPUT = 'features/validation/delta_deltas.npy'
VALID_CONCATENATED_OUTPUT = 'features/validation/concatenated_features.npy'
VALID_FUNCTIONALS_OUTPUT = 'features/validation/functionals.npy'


train_wav_w_labels = pd.read_csv(f'{KAGGLE_DATA}/train.txt', sep=",", header=2, names=["wav_name", "label"])
train_wav_w_labels = train_wav_w_labels.sort_values("wav_name")

valid_wav_w_labels = pd.read_csv(f'{KAGGLE_DATA}/validation.txt', sep=",", header=2, names=["wav_name", "label"])
valid_wav_w_labels = valid_wav_w_labels.sort_values("wav_name")

print(len(train_wav_w_labels))

# Define feature matrices for training data
log_mel_spect_matrix = np.zeros((len(train_wav_w_labels), 98, 40))
mfcc_matrix = np.zeros((len(train_wav_w_labels), 98, 13))
delta_mfcc_matrix = np.zeros((len(train_wav_w_labels), 98, 13))
delta_delta_mfcc_matrix = np.zeros((len(train_wav_w_labels), 98, 13))
concatenated_wav_matrix = np.zeros((len(train_wav_w_labels), 98, 39))

#define validation matrix of shape ((N, 98, 39)
validation_wav_matrix = np.zeros((len(valid_wav_w_labels), 98, 39))

wav_index = 0 

for wav_file in train_wav_w_labels['wav_name']:
    print(f"Processing file: {wav_file}")

    rate, signal = scipy.io.wavfile.read(f'{TRAIN_PATH}/{wav_file}')

    np_signal = np.array(signal)

    log_mel_spect, mfccs_c0, delta_mfccs_c0, delta_deltas_mfcc, concatenated_features = extract_mfcc(
        signal=np_signal,
        sample_rate=rate,
        NFFT=512,
        pre_emp_alpha=0.97,
        num_filters=40
    )

    # Append extracted features to the respective matrices at position N

    log_mel_spect_matrix[wav_index] = log_mel_spect
    mfcc_matrix[wav_index] = mfccs_c0
    delta_mfcc_matrix[wav_index] = delta_mfccs_c0
    delta_delta_mfcc_matrix[wav_index] = delta_deltas_mfcc
    concatenated_wav_matrix[wav_index] = concatenated_features

    wav_index += 1

with open(TRAIN_FILTER_BANKS_OUTPUT, 'wb') as f:
    np.save(f, log_mel_spect_matrix)

with open(TRAIN_MFCC_OUTPUT, 'wb') as f:
    np.save(f, mfcc_matrix)

with open(TRAIN_DELTAS_OUTPUT, 'wb') as f:
    np.save(f, delta_mfcc_matrix)

with open(TRAIN_DELTA_DELTAS_OUTPUT, 'wb') as f:
    np.save(f, delta_delta_mfcc_matrix)

with open(TRAIN_CONCATENATED_OUTPUT, 'wb') as f:
    np.save(f, concatenated_wav_matrix)

print("Feature extraction completed and saved to .npy files.")
print("log_mel_spect_matrix shape:", log_mel_spect_matrix.shape)
print("mfcc_matrix shape:", mfcc_matrix.shape)
print("delta_mfcc_matrix shape:", delta_mfcc_matrix.shape)
print("delta_delta_mfcc_matrix shape:", delta_delta_mfcc_matrix.shape)
print("concatenated_wav_matrix shape:", concatenated_wav_matrix.shape)

compute_functionals_for_concatenated_features(functionals_output_path=TRAIN_FUNCTIONALS_OUTPUT, concatenated_features_path=TRAIN_CONCATENATED_OUTPUT)