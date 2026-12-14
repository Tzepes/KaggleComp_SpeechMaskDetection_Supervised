# Remember to make sure the input data for the resnet is 0 mean
import numpy as np

TRAIN_MFCC_SPECTOGRAM = f'./features/train/train_mfcc.npy'
TRAIN_MEL_SPECTOGRAM = f'./features/train/train_filter_bank.npy'

mfcc_spectogram = np.load(TRAIN_MFCC_SPECTOGRAM)
mel_spectogram = np.load(TRAIN_MEL_SPECTOGRAM)

print(mfcc_spectogram.shape)
print(mel_spectogram.shape)
