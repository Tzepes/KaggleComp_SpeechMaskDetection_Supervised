import numpy as np
import matplotlib.pyplot as plt

import scipy.io.wavfile
from scipy.fftpack import dct

import pandas as pd

import os

import math

from data_pipeline.kaggle_data_downloader import get_kaggle_data_path

def pre_emphasis(signal, alpha=0.97):
    """
    Apply pre-emphasis filter to the input signal.
    The pre-emphasis filter can be applied to a signal x 
    using the first order filter in the following equation: 
    
    y(t)=x(t)−αx(t−1)
    
    Parameters:
    - signal: The input audio signal (1D numpy array).
    - alpha: The pre-emphasis coefficient (default is 0.97).
    
    Returns:
    - emphasized_signal: The pre-emphasized audio signal.
    """

    t0 = signal[0]
    y_t = signal[1:] - alpha * signal[:-1]
    
    emphasized_signal = np.append(t0, y_t)
    return emphasized_signal

def frame_signal(emph_signal, sample_rate, frame_size=0.025, frame_stride=0.01):
    """
    Frame the signal into overlapping frames.

    We do a framelevel extraction (40 msec hop size), as suggested in `Schuller et al 2020.`
    This process is splitting the signal into short-time frames. A Fourier transform across the entire signal can result into losing frequency contours.
    Doing fourier over short time frame windows is a solution. `

    With 16 kHz audio:

    seconds	samples
    - frame length	25 ms	400
    - step between frame starts	10 ms	160
    - overlap	15 ms	240

    Frame 0 covers samples 0–399, frame 1 covers 160–559, frame 2 covers 320–719, and so on, each starting 160 samples after the previous one.
    So:
    - F - Frame length
    - ST - Step
    - O - overlap
    - [F1 F2] - interval of one frame

    F1n = F1n-1 + ST

    F2n = F1n + F

    On = |O - F2n| - overlap with previous frame


    The target output is a 2-D array of shape (num_frames, 400), about (98, 400) for a 1-second clip. Each row is one 25 ms slice.
        
    Parameters:
    - signal: The input audio signal (1D numpy array).
    - sample_rate: The sample rate of the signal.
    - frame_size: The length of each frame in seconds (default is 0.025s).
    - frame_stride: The step between successive frames in seconds (default is 0.01s).
    
    Returns:
    - frames: A 2D numpy array where each row is a frame of the signal.
    """

    sample_convert = int(sample_rate / 1000)

    frame_length = 25 * sample_convert
    step = 10 * sample_convert
    overlap = 15 * sample_convert

    sample_count = int((len(emph_signal) - frame_length) / step + 1)

    # split one wav file by the defined parameters
    frames_list = np.zeros((sample_count, frame_length))

    frame_start = 0
    frame_end = frame_start + frame_length

    for idx in range(sample_count):
        frame = emph_signal[frame_start:frame_end]

        frames_list[idx, :] = frame

        frame_start += step
        frame_end += step


    # HammingWindow(frames)
    # 0.54 − 0.46·cos(2πk/(F−1))
    framed_window = frames_list * np.hamming(frame_length)

    return framed_window

def fourier_transform(framed_window, NFFT):
    """
    Compute the Fourier Transform of each frame and return the magnitude and power spectrum.
    
    Parameters:
    - framed_window: A 2D numpy array where each row is a frame of the signal.
    - NFFT: The number of FFT points.
    
    Returns:
    - frames_mag: The magnitude spectrum of the frames.
    - frames_pow_spect: The power spectrum of the frames.
    """

    # Compute the fourier transform
    frames_mag = np.absolute(np.fft.rfft(framed_window, NFFT)) # Compute the one-dimensional discrete Fourier Transform for real input

    # Compute the power spectrum
    # P = (FFT(frame)^2)/NFFT
    frames_pow_spect = ((frames_mag ** 2)/NFFT)

    return frames_pow_spect

def mel_filter_bank(sample_rate, NFFT, num_filters=40, frames_pow_spect=None):
    """
    Create a Mel filter bank.
    
    Parameters:
    - sample_rate: The sample rate of the signal.
    - NFFT: The number of FFT points.
    - num_filters: The number of filters in the filterbank (default is 26).
    
    Returns:
    - filter_bank: A 2D numpy array representing the Mel filter bank.
    """

    def left_slope(filter_bank, m, l, c):
        row = m-1

        for k in range(l, c):
            filter_bank[row, k] = (k - l) / (c - l)

    def right_slope(filter_bank, m, r, c):
        row = m-1

        for k in range(c, r):
            filter_bank[row, k] = (r - k) / (r - c)

    
    mel_upper_limit = sample_rate / 2 # spectrum only contains frequencies up to half the sample rate

    # The mel scale, mel(f) = 2595 · log10(1 + f/700), gives low frequencies more filters than high ones.
    mel_value = 2595 * np.log10((1 + mel_upper_limit/700)) 
    # filters will have rows of 257 weights over frequency bins
    # we end up getting a shape of (40, 257).

    mel_list = np.linspace(0, mel_value, num_filters + 2) # we do 42, 
    # becaue the points are left edge, 40 peaks, right edge = num_filters + 2, spaced evenly in mel from 0 to 2840

    hertz_value = (700 * (10**(mel_list/2595)-1)) # apply the invers formula, converting the mel list of points to hz values

    fft_bin = np.floor((NFFT + 1 ) * hertz_value / sample_rate) # Convert each frequency to the nearest FFT bin

    fbank_matrix = np.zeros((num_filters, int(np.floor(NFFT / 2 + 1))))

    # For filter m (m = 1 … 40)
    # l - left = m - 1
    # c - center = m
    # r - right = m+1
    for m in range(1, num_filters + 1):
        l = int(fft_bin[m - 1])
        c = int(fft_bin[m])
        r = int(fft_bin[m+1])

        left_slope(fbank_matrix, m, l, c)
        right_slope(fbank_matrix, m, r, c)

    mel_spect = np.dot(frames_pow_spect, fbank_matrix.T)
    eps = np.finfo(float).eps # use to prevent log of 0
    log_mel_spect = 10 * np.log10(mel_spect + eps)

    return log_mel_spect

def delta_coefficient(mfcc, N=2):
    """
    Compute delta coefficients of MFCCs.
    mfcc: numpy array of shape (num_frames, num_coefficients)
    N: neighbouring frames on each side
    Returns: numpy array of shape (num_frames, num_coefficients) containing delta coefficients
    """
    num_frames, num_coefficients = np.shape(mfcc)
    
    mfcc_padded = np.pad(mfcc, pad_width=((N, N), (0, 0)), mode='edge')
    delta_mfcc = np.zeros((num_frames, num_coefficients))

    denominator_n = 2 * sum(n**2 for n in range(1, N + 1))  # denominator for normalization

    for t in range(num_frames):
        numerator = 0
        centre = t + N  # frame t's position in the padded array

        for n in range(1, N + 1):
            numerator += n * (mfcc_padded[centre + n] - mfcc_padded[centre - n])
            
        delta_mfcc[t] = numerator / denominator_n 
    
    return delta_mfcc

def extract_mfcc(signal=None, sample_rate=None, NFFT=None, pre_emp_alpha=None, num_filters=26, num_coeffs=13, frame_size=0.025, frame_stride=0.01):
    """
    Extract MFCC features from an audio signal.
    
    Parameters:
    - signal: The audio signal from which to compute features. Should be an N x 1 array.
    - sample_rate: The sample rate of the signal.
    - num_filters: The number of filters in the filterbank.
    - num_coeffs: The number of cepstral coefficients to return.
    - frame_size: The length of each frame in seconds.
    - frame_stride: The step between successive frames in seconds.
    
    Returns:
    - mfccs: A numpy array of shape (num_frames, num_coeffs) containing the MFCC features.
    """


    signal = np.array(signal)

    # # Pre-emphasis
    # The pre-emphasis filter can be applied to a signal x 
    # using the first order filter in the following equation: y(t)=x(t)−αx(t−1)
    emph_signal = pre_emphasis(signal, alpha=pre_emp_alpha)
    
    # Framing
    framed_window = frame_signal(emph_signal, sample_rate)

    # Fourier transform and Power Spectrum
    frames_pow_spect = fourier_transform(framed_window, NFFT)

    # Mel Filter Bank
    log_mel_spect = mel_filter_bank(sample_rate, NFFT, num_filters, frames_pow_spect)

    #TODO:
    # Tried keeping mfccs between 1-12 and 0-12 ([:13]) and compare
    mfccs = dct(log_mel_spect, type=2, norm='ortho')
    mfccs_c0 = mfccs[:, 0:13]
    mfccs_c1 = mfccs[:, 1:13]

    delta_mfccs_c0 = delta_coefficient(mfccs_c0, N=2)
    
    delta_deltas_mfcc = delta_coefficient(delta_mfccs_c0, N=2)

    concatenated_features = np.concatenate((mfccs_c0, delta_mfccs_c0, delta_deltas_mfcc), axis=1)

    # return all listed features which will be appended to an (N, 98, 39) array
    
    return log_mel_spect, mfccs_c0, delta_mfccs_c0, delta_deltas_mfcc, concatenated_features

def extract_functionals(signal=None):
    """
    Extract functional features from the audio signal.
    Per entered signal, we compute 9 statistics:
    - mean, standard deviation, min, max 
    - the three quartiles (25th, 50th, 75th percentiles)
    - skewness and kurtosis

    This gives 9 * 39(columns of signal) = 351 features per signal.
    
    Returns:
    - functionals: The stacked statistics of the MFFCS in a (N, 351) shape
    """
    #axis will be 1 because thats the axis of time
    signal_mean = np.mean(signal, axis=1)
    signal_std = np.std(signal, axis=1)
    signal_min = np.min(signal, axis=1)
    signal_max = np.max(signal, axis=1)

    signal_q1 = np.percentile(signal, 25, axis=1)
    signal_q2 = np.percentile(signal, 50, axis=1)
    signal_q3 = np.percentile(signal, 75, axis=1)
    signal_skewness = scipy.stats.skew(signal, axis=1)
    signal_kurtosis = scipy.stats.kurtosis(signal, axis=1)

    stacked_stats = np.column_stack((signal_mean, signal_std, signal_min, signal_max, signal_q1, signal_q2, signal_q3, signal_skewness, signal_kurtosis))

    #Check for NaN values in the stacked_stats array
    if np.isnan(stacked_stats).any():
        print("Warning: NaN values found in the stacked_stats array. Replacing NaN with 0.")
        stacked_stats = np.nan_to_num(stacked_stats)
    
    return stacked_stats
