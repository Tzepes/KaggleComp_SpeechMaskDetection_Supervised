from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

TUNNING_OUTPUTS = f'data/svm_treshold_tune.csv'

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

threshold_results = []

thresholds = np.arange(-2, 2.01, 0.1) # generate threshhold values from -2.0 to 2.0, 0 included

svm_pipeline = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("svm", SVC(C=10, gamma=0.001, kernel='rbf')) 
])

svm_pipeline.fit(train_functionals, train_labels)
svm_scores = svm_pipeline.decision_function(valid_functionals)

for threshold in thresholds:

    svm_pred = np.where(
        svm_scores > threshold,
        1,
        0
    )

    precision = precision_score(valid_labels, svm_pred)
    recall = recall_score(valid_labels, svm_pred)
    uar = recall_score(valid_labels, svm_pred, average='macro')
    accuracy = accuracy_score(valid_labels, svm_pred)
    f1 = f1_score(valid_labels, svm_pred)

    threshold_results.append({
        'threshold': threshold,
        'precision': precision,
        'recall': recall,
        'UAR': uar,
        'accuracy': accuracy,
        'F1': f1
    })
    

thresholds_df = pd.DataFrame(threshold_results)

thresholds_df = thresholds_df.sort_values(by='UAR', ascending=False)

thresholds_df.to_csv(TUNNING_OUTPUTS, index=False)

print(thresholds_df)

closest_threshold = thresholds_df.iloc[
    (thresholds_df['threshold'] - median_threshold).abs().argsort()[:1]
]

print(closest_threshold)