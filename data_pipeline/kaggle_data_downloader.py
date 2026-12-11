import os
from pathlib import Path

import kagglehub
path = None

def get_kaggle_data_path():
    path = kagglehub.competition_download('unibuc-speech-mask')

    print(path)

    return path