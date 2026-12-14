import pandas as pd
import numpy as np

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path


def get_MFC_functionals():

    path = get_kaggle_data_path()
    
    FUNCTIONAL_NAMES_PATH = f'./features/functional_feature_names.csv'

    TRAIN_FUNCTIONALS_PATH = f'./features/train/train_functionals.npy'
    VALID_FUNCTIONALS_PATH = f'./features/validation/valid_functionals.npy'
    TEST_FUNCTIONALS_PATH = f'./features/test/test_functionals.npy'

    KAGGLE_TRAIN_TXT = f'{path}/train.txt'
    KAGGLE_VALID_TXT = f'{path}/validation.txt'
    KAGGLE_TEST_TXT = f'{path}/test.txt'

    kaggle_train_df = pd.read_csv(KAGGLE_TRAIN_TXT, sep=",", header=None, names=["wav_name", "label"])
    kaggle_train_df = kaggle_train_df.sort_values("wav_name")

    #get the index of the wav corresponding to the wav's position in a feature array
    kaggle_train_df["idx"] = kaggle_train_df["wav_name"].str.extract(r"(\d+)\.wav$", expand=False).astype(int) - 100001

    kaggle_valid_df = pd.read_csv(KAGGLE_VALID_TXT, sep=",", header=None, names=["wav_name", "label"])
    kaggle_valid_df = kaggle_valid_df.sort_values("wav_name")

    kaggle_valid_df["idx"] = kaggle_valid_df["wav_name"].str.extract(r"(\d+)\.wav$", expand=False).astype(int) - 100001

    kaggle_test_df = pd.read_csv(KAGGLE_TEST_TXT, sep=",", header=None, names=["wav_name"])
    kaggle_test_df = kaggle_test_df.sort_values("wav_name")

    kaggle_test_df["idx"] = kaggle_test_df["wav_name"].str.extract(r"(\d+)\.wav$", expand=False).astype(int) - 100001

    kaggle_test_df = pd.read_csv(KAGGLE_TEST_TXT, sep=",", header=None, names=["wav_name"])
    kaggle_test_df = kaggle_test_df.sort_values("wav_name")

    kaggle_test_df["idx"] = kaggle_test_df["wav_name"].str.extract(r"(\d+)\.wav$", expand=False).astype(int) - 100001


    functional_names = pd.read_csv(FUNCTIONAL_NAMES_PATH)["feature_name"].to_list()

    train_functionals = np.load(TRAIN_FUNCTIONALS_PATH)
    train_labels = kaggle_train_df["label"].to_list()

    valid_functionals = np.load(VALID_FUNCTIONALS_PATH)
    valid_labels = kaggle_valid_df["label"].to_list()

    test_functionals = np.load(TEST_FUNCTIONALS_PATH)

    train_plus_valid_concatenated = np.concatenate((train_functionals, valid_functionals), axis=0) 
    train_plus_valid_concatenated_labels = np.concatenate((train_labels, valid_labels), axis=0)

    return functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df


# def get_MFC_functionals_withoutZero():

#     train_withoutzero = np.load(TRAIN_WITHOUTZERO_PATH)

#     valid_withoutzero = np.load(VALID_WITHOUTZERO_PATH)

#     test_withoutzero = np.load(TEST_WITHOUTZERO_PATH)

#     train_plus_valid_withoutzero = np.concatenate((train_withoutzero, valid_withoutzero), axis=0) 