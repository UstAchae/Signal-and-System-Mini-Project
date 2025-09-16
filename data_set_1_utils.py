import os
import scipy.io
import numpy as np
from scipy.signal import resample, spectrogram, medfilt

# Automatically detect the current working directory
current_dir = os.getcwd()
# Load .mat file
file_path = file_path = os.path.join(current_dir, "Cw2fluid_and_solid_data.mat")
data = scipy.io.loadmat(file_path)

# Read sampling rate
fs = data.get("Fs", None)
if fs is None:
    raise ValueError("No sampling rate (Fs) found in the .mat file.")
fs = fs.item()

# Extract solid swallowing data
solid_data = data.get("solid")
if solid_data is None:
    raise ValueError("No 'solid' key found in the .mat file.")

solid_signals = [np.squeeze(s[0]) for s in solid_data]

# **Noise detection parameters**
NOISE_THRESHOLD_RATIO = 0.1  # 10% of max RMS as threshold
MIN_NON_NOISE_DURATION = 0.2  # Minimum duration for non-noise regions (200ms)
SMOOTHING_WINDOW = 8  # Smoothing window for RMS
def detect_non_noise(y, sr):
    frame_size = int(sr * 0.02)  # 20ms window
    hop_size = frame_size // 2  # 10ms hop size

    # Compute RMS using sliding window approach
    rms = np.array([np.sqrt(np.mean(y[i:i + frame_size] ** 2)) for i in range(0, len(y) - frame_size, hop_size)])

    # Smooth RMS using a moving average filter
    rms = np.convolve(rms, np.ones(SMOOTHING_WINDOW) / SMOOTHING_WINDOW, mode='same')

    # Define non-noise detection threshold
    non_noise_threshold = NOISE_THRESHOLD_RATIO * np.max(rms)

    # Identify non-noise regions (RMS above threshold)
    is_non_noise = rms > non_noise_threshold
    non_noise_indices = np.where(is_non_noise)[0]  

    if len(non_noise_indices) == 0:
        return None  # No non-noise detected

    # Identify non-noise segments
    non_noise_events = []
    start_idx = non_noise_indices[0]

    for i in range(1, len(non_noise_indices)):
        if non_noise_indices[i] != non_noise_indices[i - 1] + 1:  # Found a new segment
            end_idx = non_noise_indices[i - 1]
            duration = (end_idx - start_idx) * hop_size / sr  
            if duration >= MIN_NON_NOISE_DURATION:
                non_noise_events.append((start_idx * hop_size, end_idx * hop_size))

            start_idx = non_noise_indices[i]

    # Record the last segment
    end_idx = non_noise_indices[-1]
    duration = (end_idx - start_idx) * hop_size / sr
    if duration >= MIN_NON_NOISE_DURATION:
        non_noise_events.append((start_idx * hop_size, end_idx * hop_size))

    return non_noise_events if non_noise_events else None


def compute_snr(y, non_noise_indices):
    """Compute Signal-to-Noise Ratio (SNR) based on detected non-noise regions."""
    P_total = np.mean(y**2) if len(y) > 0 else 1e-10  

    if non_noise_indices is not None and len(non_noise_indices) > 0:
        # Compute signal power from non-noise regions
        signal_samples = np.concatenate([y[start:end + 1] for start, end in non_noise_indices])
        P_signal = np.mean(signal_samples**2) if len(signal_samples) > 0 else 1e-10

        # Compute noise power (excluding signal parts)
        noise_mask = np.ones(len(y), dtype=bool)
        for start, end in non_noise_indices:
            noise_mask[start:end + 1] = False  
        noise_part = y[noise_mask]

        P_noise = np.mean(noise_part**2) if len(noise_part) > 0 else 1e-10

        # Compute SNR
        snr = 10 * np.log10(P_signal / P_noise)
    else:
        snr = None  

    return snr, P_total

def plot_waveform(ax, time_resampled, signal_resampled, non_noise_events, sr, snr, P_total):
    ax.clear()

    # Plot waveform
    ax.plot(time_resampled, signal_resampled, color="b", label="Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")

    # Highlight non-noise regions
    if non_noise_events:
        for start_idx, end_idx in non_noise_events:
            start_time, end_time = time_resampled[start_idx], time_resampled[end_idx]
            ax.axvspan(start_time, end_time, color="red", alpha=0.3, label="Non-Noise Region")

    # Add legend
    legend_labels = [
        f"Sample Rate: {sr} Hz",
        f"SNR: {snr:.2f} dB" if snr is not None else "SNR: N/A",
        f"Total Power: {P_total:.4f}"
    ]
    ax.legend(legend_labels, loc="upper right")

MIN_BANDWIDTH = 5  # Ignore bandwidths smaller than 5 Hz
THRESHOLD_RATIO = 0.1  # Increase threshold to 10% of max power
def compute_bandwidth(signal, sr, alpha=THRESHOLD_RATIO):
    """Compute the essential bandwidth based on a power threshold."""
    Y = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(signal), d=1 / sr)
    power_spectrum = np.abs(Y[:len(Y) // 2]) ** 2  # Take only positive frequencies

    # **Apply median filter to smooth the power spectrum**
    power_spectrum = medfilt(power_spectrum, kernel_size=5)

    # Set threshold as a percentage of the max power
    threshold = alpha * np.max(power_spectrum)

    # Identify frequency indices above threshold
    valid_indices = np.where(power_spectrum >= threshold)[0]

    if len(valid_indices) == 0:
        return None  # No significant frequencies

    # Identify contiguous frequency regions
    bandwidths = []
    start_idx = valid_indices[0]

    for i in range(1, len(valid_indices)):
        if valid_indices[i] != valid_indices[i - 1] + 1:  # Discontinuity detected
            low_freq, high_freq = freqs[start_idx], freqs[valid_indices[i - 1]]
            if high_freq - low_freq >= MIN_BANDWIDTH:
                bandwidths.append((low_freq, high_freq))
            start_idx = valid_indices[i]

    # Append the last detected bandwidth if valid
    low_freq, high_freq = freqs[start_idx], freqs[valid_indices[-1]]
    if high_freq - low_freq >= MIN_BANDWIDTH:
        bandwidths.append((low_freq, high_freq))

    return bandwidths


def plot_frequency_spectrum(ax, signal_resampled, sr):
    """Plot the frequency spectrum of the signal and highlight essential bandwidth."""
    ax.clear()
    N = len(signal_resampled)
    Y = np.fft.fft(signal_resampled)
    freqs = np.fft.fftfreq(N, d=1/sr)
    power_spectrum = np.abs(Y[:N//2])**2  

    # Compute bandwidth
    bandwidths = compute_bandwidth(signal_resampled, sr)

    # Plot full frequency spectrum
    ax.plot(freqs[:N//2], power_spectrum, color="g", label="Full Spectrum")

    # Highlight bandwidths
    legend_labels = ["Full Spectrum"]
    if bandwidths:
        for low_freq, high_freq in bandwidths:
            ax.axvspan(low_freq, high_freq, color="red", alpha=0.3)
            legend_labels.append(f"BW: {low_freq:.1f}-{high_freq:.1f} Hz")

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.legend(legend_labels, loc="upper right")
    ax.grid()