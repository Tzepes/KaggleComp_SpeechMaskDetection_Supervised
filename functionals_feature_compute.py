from feature_extractor_utils import extract_functionals

import numpy as np

import pandas as pd

import os 

def compute_functionals_for_concatenated_features(
        functionals_output_path = 'features/functionals.npy',                                           
        concatenated_features_path = 'features/concatenated_features.npy', 
        functional_names_output_path = 'features/functional_feature_names.csv',
        ):
    FUNCTIONALS_OUTPUT = functionals_output_path
    CONCATENATED_PATH = concatenated_features_path
    FUNCTIONAL_NAMES_OUTPUT = functional_names_output_path

    concatenated_wav_matrix = np.load(CONCATENATED_PATH)

    functionals_concatenated_matrix = extract_functionals(concatenated_wav_matrix)    

    print(f"Functionals for Concatenated Features shape: {functionals_concatenated_matrix.shape}")

    with open(FUNCTIONALS_OUTPUT, 'wb') as f:
        np.save(f, functionals_concatenated_matrix)

    # Feature names -> 351 names saved along the matrix
    # We will have a list of 351 names for the functionals features, 
    # which will be saved in a separate csv file

    # c0 … c12: the MFCCs (columns 0–12)
    # delta_c0 … delta_c12: the delta MFCCs (columns 13–25)
    # delta_delta_c0 … delta_delta_c12: the delta-delta MFCCs (columns 26–38)

    # if the feature name file already exists, skip
    
    if not os.path.exists(functional_names_output_path):
        functional_feature_names_list = []

        colmns = 0
        for stat in["mean", "std", "min", "max", "q1", "q2", "q3", "skewness", "kurtosis"]:
            for mfc_idx in range(13):
                functional_feature_names_list.append(f"{stat}_c{mfc_idx}")

            for delta_idx in range(13):
                functional_feature_names_list.append(f"{stat}_d{delta_idx}")

            for delta_delta_idx in range(13):
                functional_feature_names_list.append(f"{stat}_dd{delta_delta_idx}")
            
        assert len(functional_feature_names_list) == functionals_concatenated_matrix.shape[1], "Length of functional names list does not match shape of functionals matrix"

        functional_names_df = pd.DataFrame(functional_feature_names_list, columns=['feature_name'])
        functional_names_df.to_csv(FUNCTIONAL_NAMES_OUTPUT, index=False)

    else:
        print("Functionals featuers name file already exists.")