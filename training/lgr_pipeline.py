from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score, precision_score

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()

train_plus_valid = np.concatenate((train_functionals, valid_functionals), axis=0) 
train_plus_valid_labels = np.concatenate((train_labels, valid_labels), axis=0)

tuned_pipeline_lgr = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("lgr", LogisticRegression(alpha=10, max_iter=5000, l1_ratio=0.5, solver='saga')) 
])

lgr_tuned = tuned_pipeline_lgr.fit(train_plus_valid, train_plus_valid_labels)
test_predictions_tuned_lgr = lgr_tuned.predict(test_functionals)

lgr_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_tuned_lgr})
lgr_DF.to_csv("lgr_tuned.csv", index=False)   