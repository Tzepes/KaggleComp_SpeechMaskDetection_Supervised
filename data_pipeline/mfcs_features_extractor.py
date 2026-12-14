import os
import pandas as pd
import scipy
import numpy as np

from utils.feature_extractor_utils import extract_mfcc
from utils.functionals_feature_compute import compute_functionals_for_concatenated_features

KAGGLE_DATA = f'/home/andrei/.cache/kagglehub/competitions/unibuc-speech-mask'
TRAIN_PATH = f'{KAGGLE_DATA}/train/train'
VALIDATION_PATH = f'{KAGGLE_DATA}/validation/validation'
TEST_PATH = f'{KAGGLE_DATA}/test/test'

TRAIN_FILTER_BANKS_OUTPUT = 'features/train/train_filter_bank.npy'
TRAIN_MFCC_OUTPUT = 'features/train/train_mfcc.npy'
TRAIN_DELTAS_OUTPUT = 'features/train/train_deltas.npy'
TRAIN_DELTA_DELTAS_OUTPUT = 'features/train/train_delta_deltas.npy'
TRAIN_CONCATENATED_OUTPUT = 'features/train/train_concatenated_features.npy'
TRAIN_FUNCTIONALS_OUTPUT = 'features/train/train_functionals.npy'

VALID_FILTER_BANKS_OUTPUT = 'features/validation/valid_filter_bank.npy'
VALID_MFCC_OUTPUT = 'features/validation/valid_mfcc.npy'
VALID_DELTAS_OUTPUT = 'features/validation/valid_deltas.npy'
VALID_DELTA_DELTAS_OUTPUT = 'features/validation/valid_delta_deltas.npy'
VALID_CONCATENATED_OUTPUT = 'features/validation/valid_concatenated_features.npy'
VALID_FUNCTIONALS_OUTPUT = 'features/validation/valid_functionals.npy'

TEST_FILTER_BANKS_OUTPUT = 'features/test/test_filter_bank.npy'
TEST_MFCC_OUTPUT = 'features/test/test_mfcc.npy'
TEST_DELTAS_OUTPUT = 'features/test/test_deltas.npy'
TEST_DELTA_DELTAS_OUTPUT = 'features/test/test_delta_deltas.npy'
TEST_CONCATENATED_OUTPUT = 'features/test/test_concatenated_features.npy'
TEST_FUNCTIONALS_OUTPUT = 'features/test/test_functionals.npy'

train_wav_w_labels = pd.read_csv(f'{KAGGLE_DATA}/train.txt', sep=",", header=None, names=["wav_name", "label"])
train_wav_w_labels = train_wav_w_labels.sort_values("wav_name")

valid_wav_w_labels = pd.read_csv(f'{KAGGLE_DATA}/validation.txt', sep=",", header=None, names=["wav_name", "label"])
valid_wav_w_labels = valid_wav_w_labels.sort_values("wav_name")

test_wav_w_labels = pd.read_csv(f'{KAGGLE_DATA}/test.txt', sep=",", header=None, names=["wav_name", "label"])
test_wav_w_labels = test_wav_w_labels.sort_values("wav_name")

print(len(train_wav_w_labels))
print(len(valid_wav_w_labels))
print(len(test_wav_w_labels))

run_chooser = [False, False, True] # choose between computing for train, validation, test

def wav_features_loop(wav_list, input_path):
    list_length = len(wav_list)

    # Define feature matrices for training data
    log_mel_spect_matrix = np.zeros((list_length, 98, 40))
    mfcc_matrix = np.zeros((list_length, 98, 13))
    delta_mfcc_matrix = np.zeros((list_length, 98, 13))
    delta_delta_mfcc_matrix = np.zeros((list_length, 98, 13))
    concatenated_wav_matrix = np.zeros((list_length, 98, 39))

    wav_index = 0 
    
    for wav_file in wav_list:
        print(f"Processing file: {wav_file}")

        rate, signal = scipy.io.wavfile.read(f'{input_path}/{wav_file}')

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

    return log_mel_spect_matrix, mfcc_matrix, delta_mfcc_matrix, delta_delta_mfcc_matrix, concatenated_wav_matrix

if run_chooser[0] == True:
    train_log_mel, train_mffc, train_delta, train_delta_delta, train_concatenated = wav_features_loop(train_wav_w_labels['wav_name'], TRAIN_PATH)

    with open(TRAIN_FILTER_BANKS_OUTPUT, 'wb') as f:
        np.save(f, train_log_mel)

    with open(TRAIN_MFCC_OUTPUT, 'wb') as f:
        np.save(f, train_mffc)

    with open(TRAIN_DELTAS_OUTPUT, 'wb') as f:
        np.save(f, train_delta)

    with open(TRAIN_DELTA_DELTAS_OUTPUT, 'wb') as f:
        np.save(f, train_delta_delta)

    with open(TRAIN_CONCATENATED_OUTPUT, 'wb') as f:
        np.save(f, train_concatenated)

    print("Training feature extraction completed and saved to .npy files.")
    print("log_mel_spect_matrix shape:", train_log_mel.shape)
    print("mfcc_matrix shape:", train_mffc.shape)
    print("delta_mfcc_matrix shape:", train_delta.shape)
    print("delta_delta_mfcc_matrix shape:", train_delta_delta.shape)
    print("concatenated_wav_matrix shape:", train_concatenated.shape)

    train_functionals_concatenated_matrix = compute_functionals_for_concatenated_features(functionals_output_path=TRAIN_FUNCTIONALS_OUTPUT, concatenated_features_path=TRAIN_CONCATENATED_OUTPUT)

    with open(TRAIN_FUNCTIONALS_OUTPUT, 'wb') as f:
        np.save(f, train_functionals_concatenated_matrix)

## ------------------------------------------------------------------------------------------------VALIDATION FILES------------------------------------------------------------------

if run_chooser[1] == True:
    valid_log_mel, valid_mffc, valid_delta, valid_delta_delta, valid_concatenated = wav_features_loop(valid_wav_w_labels['wav_name'], VALIDATION_PATH)

    with open(VALID_FILTER_BANKS_OUTPUT, 'wb') as f:
        np.save(f, valid_log_mel)

    with open(VALID_MFCC_OUTPUT, 'wb') as f:
        np.save(f, valid_mffc)

    with open(VALID_DELTAS_OUTPUT, 'wb') as f:
        np.save(f, valid_delta)

    with open(VALID_DELTA_DELTAS_OUTPUT, 'wb') as f:
        np.save(f, valid_delta_delta)

    with open(VALID_CONCATENATED_OUTPUT, 'wb') as f:
        np.save(f, valid_concatenated)

    print("Validation feature extraction completed and saved to .npy files.")
    print("log_mel_spect_matrix shape:", valid_log_mel.shape)
    print("mfcc_matrix shape:", valid_mffc.shape)
    print("delta_mfcc_matrix shape:", valid_delta.shape)
    print("delta_delta_mfcc_matrix shape:", valid_delta_delta.shape)
    print("concatenated_wav_matrix shape:", valid_concatenated.shape)

    valid_functionals_concatenated_matrix = compute_functionals_for_concatenated_features(functionals_output_path=VALID_FUNCTIONALS_OUTPUT, concatenated_features_path=VALID_CONCATENATED_OUTPUT)

    with open(VALID_FUNCTIONALS_OUTPUT, 'wb') as f:
        np.save(f, valid_functionals_concatenated_matrix)


## ------------------------------------------------------------------------------------------------TEST FILES------------------------------------------------------------------

if run_chooser[2] == True:

    test_log_mel, test_mffc, test_delta, test_delta_delta, test_concatenated = wav_features_loop(test_wav_w_labels['wav_name'], TEST_PATH)

    with open(TEST_FILTER_BANKS_OUTPUT, 'wb') as f:
        np.save(f, test_log_mel)

    with open(TEST_MFCC_OUTPUT, 'wb') as f:
        np.save(f, test_mffc)

    with open(TEST_DELTAS_OUTPUT, 'wb') as f:
        np.save(f, test_delta)

    with open(TEST_DELTA_DELTAS_OUTPUT, 'wb') as f:
        np.save(f, test_delta_delta)

    with open(TEST_CONCATENATED_OUTPUT, 'wb') as f:
        np.save(f, test_concatenated)

    print("Validation feature extraction completed and saved to .npy files.")
    print("log_mel_spect_matrix shape:", test_log_mel.shape)
    print("mfcc_matrix shape:", test_mffc.shape)
    print("delta_mfcc_matrix shape:", test_delta.shape)
    print("delta_delta_mfcc_matrix shape:", test_delta_delta.shape)
    print("concatenated_wav_matrix shape:", test_concatenated.shape)

    test_functionals_concatenated_matrix = compute_functionals_for_concatenated_features(functionals_output_path=TEST_FUNCTIONALS_OUTPUT, concatenated_features_path=TEST_CONCATENATED_OUTPUT)

    with open(TEST_FUNCTIONALS_OUTPUT, 'wb') as f:
        np.save(f, test_functionals_concatenated_matrix)
