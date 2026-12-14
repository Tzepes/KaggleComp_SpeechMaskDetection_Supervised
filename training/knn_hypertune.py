from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

TUNNING_OUTPUTS = f'data/knn_tune.csv'

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

results = []

n_neightbours_params = [1, 3, 5, 7, 11, 15, 21, 31, 51]
weights_param = ['uniform', 'distance'] # distance makes closer points will have greater influence than further away points
p_param = [1, 2]

for nn_tune in n_neightbours_params:
    for w_tune in weights_param:
        for p_tune in p_param:
            knn_pipeline = Pipeline(
                steps=[("scaler", StandardScaler()), 
                       ("knn", KNeighborsClassifier(n_neighbors=nn_tune, weights=w_tune, p=p_tune))]
            )

            knn = knn_pipeline.fit(train_functionals, train_labels)
            train_pred = knn.predict(train_functionals)
            valid_pred = knn.predict(valid_functionals)

            train_recall = recall_score(train_labels, train_pred)
            train_uar = recall_score(train_labels, train_pred, average='macro')

            valid_precision = precision_score(valid_labels, valid_pred)
            valid_recall = recall_score(valid_labels, valid_pred)
            valid_uar = recall_score(valid_labels, valid_pred, average='macro')
            valid_accuracy = accuracy_score(valid_labels, valid_pred)
            valid_f1 = f1_score(valid_labels, valid_pred)

            results.append({
                'neighbours': nn_tune,
                'weight': w_tune,
                'p_value': p_tune,

                'train_recall': train_recall,
                'train_UAR': train_uar,

                'valid_precision': precision_score(valid_labels, valid_pred),
                'valid_recall': recall_score(valid_labels, valid_pred),
                'valid_UAR': recall_score(valid_labels, valid_pred, average='macro'),
                'valid_accuracy': accuracy_score(valid_labels, valid_pred),
                'valid_F1': f1_score(valid_labels, valid_pred)
            })

            print()
            print(f'Tunning on neighbours={nn_tune}, weight={w_tune}, p_value={p_tune}')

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

knn_hyperparameter_values = pd.DataFrame(results)

knn_hyperparameter_values = knn_hyperparameter_values.sort_values(by='train_UAR', ascending=False)
knn_hyperparameter_values.to_csv(TUNNING_OUTPUTS, index=False)