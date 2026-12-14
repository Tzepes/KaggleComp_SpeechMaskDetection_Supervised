import pandas as pd

SVM_PREDS_PATH = f'./svm_tuned_C10_.csv'
KNN_PREDS_PATH = f'./knn_tuned.csv'
LGR_PREDS_PATH = f'./lgr_tuned.csv'

models = {
    'SVM': pd.read_csv(SVM_PREDS_PATH),
    'KNN': pd.read_csv(KNN_PREDS_PATH),
    'LGR': pd.read_csv(LGR_PREDS_PATH)
}

for model_name, df in models.items():
    mask_count = (df['label'] == 1).sum()
    total = len(df)
    percentage = mask_count / total * 100

    print(f'{model_name}: {mask_count}/{total} ({percentage:.2f}%) mask predictions')