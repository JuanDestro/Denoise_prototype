from scipy.signal import stft, istft, detrend
import numpy as np

'''
filter signal usin stft
x: signal to filter
fs: signal sample frequency
fc: cut off frequency
do_trend: remove line base by windows
'''
def filter_signal(x, fs, fc, window, window_size, overlap=None, do_detrend=False):
    if do_detrend:
        x, trend = windowed_detrend(x, window_size, overlap)

    f, t, Zxx = stft(x, fs, nperseg=window_size, window=window, noverlap=overlap)
    Zxx[f > fc] = 0.001
    _, Xrec = istft(Zxx, fs, nperseg=window_size, window=window, noverlap=overlap)
    Xrec = Xrec[:x.shape[0]]

    if do_detrend:
        Xrec += Xrec + trend

    return Xrec


def windowed_detrend(x, window_size, noverlap=None):
    detrended = np.zeros_like(x)

    if noverlap == None:
        noverlap = np.int64(window_size/2)

    nwindows = np.int64(np.ceil(x.shape[0] / noverlap))
    window_trends = np.zeros((nwindows, x.shape[0]))
    for w in range(nwindows):
        window_trends[w, w*noverlap:w*noverlap+window_size] = detrend(x[w*noverlap:w*noverlap+window_size])

    detrended = np.sum(window_trends, axis=0)/np.sum(np.abs(window_trends) > 0, axis=0)

    trend = x - detrended
    return detrended, trend