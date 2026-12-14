# Here we remove the idx 0 features, except d0 and dd0
import pandas as pd
import numpy as np

TRAIN_FUNCTIONALS = f'./features/train/train_functionals.npy'
VALIDATION_FUNCTIONALS = f'./features/validation/valid_functionals.npy'
TEST_FUNCTIONALS = f'./features/test/test_functionals.npy'

WITHOUT_ZERO_TRAIN_OUTPUT = f'features/train/train_withoutZero_functionals.npy'
WITHOUT_ZERO_VALIDATION_OUTPUT = f'features/validation/valid_withoutZero_functionals.npy'
WITHOUT_ZERO_TEST_OUTPUT = f'features/test/test_withoutZero_functionals.npy'

FEATURE_NAMES_CSV = f'./features/functional_feature_names.csv'

train_array = np.load(TRAIN_FUNCTIONALS)
valid_array = np.load(VALIDATION_FUNCTIONALS)
test_array = np.load(TEST_FUNCTIONALS)

feature_names_df = pd.read_csv(FEATURE_NAMES_CSV)

#To remove:
#functional_names['feature_name'] == 'std_c0'
list_of_names = ["mean_c0", "std_c0", "min_c0", "max_c0", "q1_c0", "q2_c0", "q3_c0", "skewness_c0", "kurtosis_c0"]

cols_to_remove = feature_names_df[feature_names_df['feature_name'].isin(list_of_names)].index.tolist()   

without_zero_train = np.delete(train_array, cols_to_remove, axis=1)
without_zero_valid = np.delete(valid_array, cols_to_remove, axis=1)   
without_zero_test = np.delete(test_array, cols_to_remove, axis=1)    

print(f'Shapes in trian,valid,test order: {np.shape(without_zero_train)}, {np.shape(without_zero_valid)}, {np.shape(without_zero_test)}')

with open(WITHOUT_ZERO_TRAIN_OUTPUT, 'wb') as f:
    np.save(f, without_zero_train)

with open(WITHOUT_ZERO_VALIDATION_OUTPUT, 'wb') as f:
    np.save(f, without_zero_valid)

with open(WITHOUT_ZERO_TEST_OUTPUT, 'wb') as f:
    np.save(f, without_zero_test)