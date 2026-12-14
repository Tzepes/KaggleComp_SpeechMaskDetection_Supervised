from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path
from data_pipeline.data_getter import get_MFC_functionals

import pandas as pd
import numpy as np

from sklearn.metrics import recall_score, accuracy_score, f1_score

functional_names, train_functionals, train_labels, valid_functionals, valid_labels, test_functionals, train_plus_valid_concatenated, train_plus_valid_concatenated_labels, kaggle_test_df = get_MFC_functionals()


# functionals_pipeline = Pipeline([
#     ("std_scaler", StandardScaler()), 
#     ("linear_svc", SVC(C=1, verbose=True)) 
# ])

# svm_baseline_functionals = functionals_pipeline.fit(train_functionals, train_labels)
# valid_pred = svm_baseline_functionals.predict(valid_functionals)

# print()
# print("Recal Score: ",recall_score(valid_labels, valid_pred))
# print("UAR Score: ",recall_score(valid_labels, valid_pred, average='macro'))
# print("Accuracy Score: ",accuracy_score(valid_labels, valid_pred))
# print("F1 Score: ", f1_score(valid_labels, valid_pred))
# print()

# train_withoutzero = np.load(TRAIN_WITHOUTZERO_PATH)

# valid_withoutzero = np.load(VALID_WITHOUTZERO_PATH)

# test_withoutzero = np.load(TEST_WITHOUTZERO_PATH)

# withoutzero_svm_pipeline = Pipeline([
#     ("std_scaler", StandardScaler()), 
#     ("linear_svc", SVC(C=1, verbose=True)) 
# ])

# svm_withoutzero = withoutzero_svm_pipeline.fit(train_withoutzero, train_labels)
# valid_withoutzero_pred = withoutzero_svm_pipeline.predict(valid_withoutzero)

# print()
# print("Recal Score: ",recall_score(valid_labels, valid_withoutzero_pred))
# print("UAR Score: ",recall_score(valid_labels, valid_withoutzero_pred, average='macro'))
# print("Accuracy Score: ",accuracy_score(valid_labels, valid_withoutzero_pred))
# print("F1 Score: ", f1_score(valid_labels, valid_withoutzero_pred))
# print()

train_valid_pipeline = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("linear_svc", SVC(C=1, verbose=True)) 
])

train_valid_withoutzero_svm_pipeline = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("linear_svc", SVC(C=1, verbose=True)) 
])

# test_predictions_baseline = svm_baseline_functionals.predict(test_functionals)

train_plus_valid = np.concatenate((train_functionals, valid_functionals), axis=0) 
train_plus_valid_labels = np.concatenate((train_labels, valid_labels), axis=0)

# train_plus_valid_withoutzero = np.concatenate((train_withoutzero, valid_withoutzero), axis=0) 

# svm_train_valid = train_valid_pipeline.fit(train_plus_valid, train_plus_valid_labels)
# test_predictions_smv_tv = svm_train_valid.predict(test_functionals)

# print(train_plus_valid_withoutzero.shape, train_plus_valid_labels.shape, test_withoutzero.shape)
# svm_withoutzero_train_valid = train_valid_withoutzero_svm_pipeline.fit(train_plus_valid_withoutzero, train_plus_valid_labels)
# test_predictions_smv_no0_tv = train_valid_withoutzero_svm_pipeline.predict(test_withoutzero)

# svm_baseline_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_baseline})
# svm_baseline_DF.to_csv("svm_baseline.csv", index=False)   

# svm_train_valid_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_smv_tv})
# svm_train_valid_DF.to_csv("svm_baseline_train_valid.csv", index=False)   

# svm_train_valid_no0_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_smv_no0_tv})
# svm_train_valid_no0_DF.to_csv("svm_baseline_no0_train_valid.csv", index=False)   


#### Tuner Hyper parameters MFCC functionals
# Best: C=10, gamma=auto, kernel=rbf

tuned_pipeline_C10 = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("svc", SVC(C=10, gamma=0.001, kernel='rbf')) 
])

svm_tuned_c10 = tuned_pipeline_C10.fit(train_plus_valid, train_plus_valid_labels)
test_predictions_tuned_smv_C10 = svm_tuned_c10.predict(test_functionals)

svmC10_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_tuned_smv_C10})
svmC10_DF.to_csv("svm_tuned_C10_.csv", index=False)   

tuned_pipeline_C30 = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("svc", SVC(C=30, gamma=0.0003, kernel='rbf')) 
])

svm_tuned_C30 = tuned_pipeline_C30.fit(train_plus_valid, train_plus_valid_labels)
test_predictions_tuned_smv_C30 = svm_tuned_C30.predict(test_functionals)

svmC30_DF = pd.DataFrame({"name": kaggle_test_df["wav_name"], "label": test_predictions_tuned_smv_C30})
svmC30_DF.to_csv("svm_tuned_C30_.csv", index=False)   

threshold_SVM_pipeline = Pipeline([
    ("std_scaler", StandardScaler()), 
    ("svc", SVC(C=10, gamma=0.001, kernel='rbf')) 
])

threshold_SVM_pipeline.fit(train_functionals, train_labels)

#Get continous decision scores
#It's kept as one vs all, or ovr as in the documentation
svm_scores = threshold_SVM_pipeline.decision_function(valid_functionals)
print(threshold_SVM_pipeline.classes_)