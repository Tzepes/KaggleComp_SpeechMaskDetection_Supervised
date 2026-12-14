from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

TUNNING_OUTPUTS = f'data/svm_tune.csv'

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

threshold_results = []

svm_pipeline = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("svm", SVC(C=10, gamma=0.001, kernel='rbf')) 
])

svm_pipeline.fit(train_plus_valid_concatenated, train_plus_valid_concatenated_labels)
svm_scores = svm_pipeline.decision_function(test_functionals)

median_threshold = np.median(svm_scores)

print(f"Median threshold: {median_threshold:.4f}")

svm_pred = np.where(
    svm_scores > median_threshold,
    1,
    0
)


svm_thershhold_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": svm_pred})
svm_thershhold_DF.to_csv("svm_thershold.csv", index=False)   
