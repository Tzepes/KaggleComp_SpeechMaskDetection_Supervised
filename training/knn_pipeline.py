from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

train_plus_valid = np.concatenate((train_functionals, valid_functionals), axis=0) 
train_plus_valid_labels = np.concatenate((train_labels, valid_labels), axis=0)

tuned_pipeline_knn = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("knn", KNeighborsClassifier(n_neighbors=15, p=1)) 
])

knn_tuned = tuned_pipeline_knn.fit(train_plus_valid, train_plus_valid_labels)
test_predictions_tuned_knn = knn_tuned.predict(test_functionals)

knn_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_tuned_knn})
knn_DF.to_csv("knn_tuned.csv", index=False)   