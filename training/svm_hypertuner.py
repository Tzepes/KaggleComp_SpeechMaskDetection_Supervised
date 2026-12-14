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

results = []

C_params = [10**-3, 10**-2, 0.1, 0.3, 1, 3, 10, 30]
gamma_params = ['auto', 0.0003, 0.001, 0.003, 0.01, 0.03]
kernel_params=['rbf', 'poly', 'sigmoid']

for C_tune in C_params:
    for gamma_tune in gamma_params:
        for kernel_tune in kernel_params:
            functionals_pipeline = Pipeline([
                ("std_scaler", StandardScaler()), 
                ("svc", SVC(C=C_tune, gamma=gamma_tune, kernel=kernel_tune)) 
            ])

            svc = functionals_pipeline.fit(train_functionals, train_labels)
            train_pred = svc.predict(train_functionals)
            valid_pred = svc.predict(valid_functionals)


            train_recall = recall_score(train_labels, train_pred)
            train_uar = recall_score(train_labels, train_pred, average='macro')

            valid_precision = precision_score(valid_labels, valid_pred)
            valid_recall = recall_score(valid_labels, valid_pred)
            valid_uar = recall_score(valid_labels, valid_pred, average='macro')
            valid_accuracy = accuracy_score(valid_labels, valid_pred)
            valid_f1 = f1_score(valid_labels, valid_pred)

            results.append({
                'C': C_tune,
                'gamma': gamma_tune,
                'kernel': kernel_tune,

                'train_recall': train_recall,
                'train_UAR': train_uar,

                'valid_precision': precision_score(valid_labels, valid_pred),
                'valid_recall': recall_score(valid_labels, valid_pred),
                'valid_UAR': recall_score(valid_labels, valid_pred, average='macro'),
                'valid_accuracy': accuracy_score(valid_labels, valid_pred),
                'valid_F1': f1_score(valid_labels, valid_pred)
            })

            print()
            print(f'Tunning on C={C_tune}, gamma={gamma_tune}, kernel={kernel_tune}')

            print("Training")
            print("Recal Score: ",train_recall)
            print("UAR Score: ",train_uar)

            print("Validation")
            print("Precision score: ", valid_precision)
            print("Recal Score: ",valid_recall)
            print("UAR Score: ", valid_uar)
            print("Accuracy Score: ",valid_accuracy)
            print("F1 Score: ", valid_f1)
            print()

svm_hyperparameter_values = pd.DataFrame(results)

svm_hyperparameter_values = svm_hyperparameter_values.sort_values(by='train_UAR', ascending=False)
svm_hyperparameter_values.to_csv(TUNNING_OUTPUTS, index=False)