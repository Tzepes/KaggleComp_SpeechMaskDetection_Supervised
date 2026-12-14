from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

ENSEMBLE_TUNE_OUTPUT = f'./data/ensemble_tuning_results.csv'

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

train_plus_valid = np.concatenate((train_functionals, valid_functionals), axis=0) 
train_plus_valid_labels = np.concatenate((train_labels, valid_labels), axis=0)

svm_pipeline = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("svc", SVC(C=10, gamma=0.001, kernel='rbf'))
])

svm_model = CalibratedClassifierCV(
    estimator=svm_pipeline,
    method='sigmoid',
    ensemble=False
)

svm_model.fit(train_functionals, train_labels)
svm_prob = svm_model.predict_proba(valid_functionals)

lgr_model = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("lgr", LogisticRegression(alpha=10, max_iter=5000, l1_ratio=0.5, solver='saga')) 
])

lgr_model.fit(train_functionals, train_labels)
lgr_prob = lgr_model.predict_proba(valid_functionals)


# Soft voting ensemble method
voting_weights = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.5, 0.5],
    [0.6, 0.4],
    [0.7, 0.3],
    [0.8, 0.2],
    [0.4, 0.6],
    [0.3, 0.7],
    [0.2, 0.8]
]

ensemble_results = []

for svm_weight, lgr_weight in voting_weights:

    ensemble_prob = (
        svm_weight * svm_prob +
        lgr_weight * lgr_prob
    ) / (svm_weight + lgr_weight)

    ensemble_pred = svm_model.classes_[
        np.argmax(ensemble_prob, axis=1)
    ]

    precision = precision_score(valid_labels, ensemble_pred)
    recall = recall_score(valid_labels, ensemble_pred)
    uar = recall_score(valid_labels, ensemble_pred, average='macro')
    accuracy = accuracy_score(valid_labels, ensemble_pred)
    f1 = f1_score(valid_labels, ensemble_pred)

    print(f"\nSVM weight: {svm_weight}, LGR weight: {lgr_weight}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"UAR:       {uar:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"F1:        {f1:.4f}")

    ensemble_results.append({
        'svm_weight': svm_weight,
        'lgr_weight': lgr_weight,
        'precision': precision,
        'recall': recall,
        'UAR': uar,
        'accuracy': accuracy,
        'F1': f1
    })

ensemble_tuning_df = pd.DataFrame(ensemble_results)

ensemble_tuning_df = ensemble_tuning_df.sort_values(
    by='UAR',
    ascending=False
)

ensemble_tuning_df.to_csv(ENSEMBLE_TUNE_OUTPUT, index=False)

print("\nBest configurations:")
print(ensemble_tuning_df)