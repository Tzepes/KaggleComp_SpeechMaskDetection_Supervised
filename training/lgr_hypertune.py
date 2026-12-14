from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

TUNNING_OUTPUTS = f'data/lgr_tune.csv'

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

results = []

alpha_param = [1000, 100, 10, 1, 0.1, 0.01] # C is derpecated, alpha is the equivalent of C = 1/alpha 
l1_param = [0, 0.5, 1]

for a_tune in alpha_param:
    for l1_tune in l1_param:
            lgr_pipeline = Pipeline(
                steps=[
                    ("scaler", StandardScaler()), 
                    ("lgr", LogisticRegression(alpha=a_tune, max_iter=5000, l1_ratio=l1_tune, solver='saga'))
                       ]
            )

            lgr = lgr_pipeline.fit(train_functionals, train_labels)
            train_pred = lgr.predict(train_functionals)
            valid_pred = lgr.predict(valid_functionals)

            train_recall = recall_score(train_labels, train_pred)
            train_uar = recall_score(train_labels, train_pred, average='macro')

            valid_precision = precision_score(valid_labels, valid_pred)
            valid_recall = recall_score(valid_labels, valid_pred)
            valid_uar = recall_score(valid_labels, valid_pred, average='macro')
            valid_accuracy = accuracy_score(valid_labels, valid_pred)
            valid_f1 = f1_score(valid_labels, valid_pred)

            results.append({
                'alpha': a_tune,
                'l1_ratio': l1_tune,

                'train_recall': train_recall,
                'train_UAR': train_uar,

                'valid_precision': precision_score(valid_labels, valid_pred),
                'valid_recall': recall_score(valid_labels, valid_pred),
                'valid_UAR': recall_score(valid_labels, valid_pred, average='macro'),
                'valid_accuracy': accuracy_score(valid_labels, valid_pred),
                'valid_F1': f1_score(valid_labels, valid_pred)
            })

            print()
            print(f'Tunning on alpha={a_tune}, l1_ratio={l1_tune}')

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

lgr_hyperparameter_values = pd.DataFrame(results)

lgr_hyperparameter_values = lgr_hyperparameter_values.sort_values(by='train_UAR', ascending=False)
lgr_hyperparameter_values.to_csv(TUNNING_OUTPUTS, index=False)