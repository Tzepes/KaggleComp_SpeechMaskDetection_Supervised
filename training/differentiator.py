import pandas as pd

SVM_PREDS_PATH = f'./svm_tuned_C10_.csv'
KNN_PREDS_PATH = f'./knn_tuned.csv'
LGR_PREDS_PATH = f'./lgr_tuned.csv'

svm_df = pd.read_csv(SVM_PREDS_PATH)
knn_df = pd.read_csv(KNN_PREDS_PATH)
lgr_df = pd.read_csv(LGR_PREDS_PATH)

agreement_svm_knn = svm_df.merge(knn_df, on='name', suffixes=('_svm', '_knn'))
agreement_svm_knn_lgr = agreement_svm_knn.merge(lgr_df, on='name')

agreement = agreement_svm_knn_lgr.rename(columns={'label': 'label_lgr'})

agreement['agreement'] = (
    (agreement['label_svm'] == agreement['label_knn']) &
    (agreement['label_knn'] == agreement['label_lgr'])
)

agreement_per_label_bySVM = ( # agreement grouped by the SVM-predicted label
    agreement.groupby('label_svm')['agreement']
      .mean()
      .mul(100)
      .reset_index(name='agreement_percentage')
)

print("Agreement groupped by SVM: ")
print(agreement_per_label_bySVM)

# percentage of the entire dataset where all three models agreed on a particular label.
agreement_per_label = pd.DataFrame({
    'label': sorted(set(agreement['label_svm']) |
                    set(agreement['label_knn']) |
                    set(agreement['label_lgr']))
})

agreement_per_label['count'] = agreement_per_label['label'].apply(
    lambda label: (
        (agreement['label_svm'] == label) &
        (agreement['label_knn'] == label) &
        (agreement['label_lgr'] == label)
    ).sum()
)

agreement_per_label['percentage'] = (
    agreement_per_label['count'] /
    len(agreement) * 100
)

print("Agreement of entire dataset: ")
print(agreement_per_label)

overall_agreement = agreement['agreement'].mean() * 100

print(f"Overall agreement: {overall_agreement:.2f}%")