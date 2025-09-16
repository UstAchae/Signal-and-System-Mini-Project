import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Automatically detect the current working directory
current_dir = os.getcwd()

# Define the folder path dynamically
folder_path = os.path.join(current_dir, "SAS_Group_project_Swallowing_sounds", "converted_wav")

# Get all .wav files in the folder
wav_files = [f for f in os.listdir(folder_path) if f.endswith(".wav")]

# Process only the first 5 audio files
wav_files = wav_files[:5]

def load_audio(file_path, sr):
    """ Load audio file and return waveform and sample rate """
    y, sr = librosa.load(file_path, sr=sr)
    return y, sr

def extract_segment(y, sr):
    """ Return the entire signal instead of a 1-second window """
    return y, 0, len(y)  # Start index = 0, End index = full length of y

def detect_swallowing(y):
    """ Return all indices where the signal exceeds the adaptive threshold """
    threshold = np.mean(abs(y)) + 8.89 * np.std(y)  # Adaptive threshold
    is_swallowing = abs(y) > threshold  # Boolean array indicating swallowing

    swallow_indices = np.where(is_swallowing)[0]  # Get all indices where swallowing occurs

    return swallow_indices if len(swallow_indices) > 0 else None  # Return all indices or None if empty


def compute_snr(y, swallow_indices):
    """Compute Signal-to-Noise Ratio (SNR) using all detected swallowing points."""
    P_total = np.mean(y**2) if len(y) > 0 else 1e-10  # Compute total power of the signal

    if swallow_indices is not None and len(swallow_indices) > 0:
        # Extract all swallowing points as the signal part
        signal_part = y[swallow_indices]

        # The remaining part is considered as noise
        noise_mask = np.ones(len(y), dtype=bool)
        noise_mask[swallow_indices] = False
        noise_part = y[noise_mask]

        # Compute power of the signal and noise
        P_swallow = np.mean(signal_part**2) if len(signal_part) > 0 else 1e-10
        P_noise = np.mean(noise_part**2) if len(noise_part) > 0 else 1e-10

        # Compute SNR (in dB)
        snr = 10 * np.log10(P_swallow / P_noise)
    else:
        snr = None  # If no swallowing is detected, set SNR to None
    
    return snr, P_total

def plot_waveform(ax, y, sr, swallow_start_time, swallow_end_time, wav_file, snr, P_total):
    """Plot full waveform and highlight swallowing region, with SNR and power info in legend."""
    t = np.linspace(0, len(y) / sr, len(y))  # Generate time axis

    # Highlight swallowing region if detected
    if swallow_start_time is not None and swallow_end_time is not None:
        ax.axvspan(swallow_start_time, swallow_end_time, color="red", alpha=0.3)

    # Plot waveform
    librosa.display.waveshow(y, sr=sr, ax=ax, color="blue", alpha=0.7)

    # Set title and axis labels
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")

    # Prepare legend labels
    legend_labels = [
        f"Sample Rate: {sr} Hz",
        f"SNR: {snr:.2f} dB" if snr is not None else "SNR: N/A",
        f"Total Power: {P_total:.4f}"
    ]

    # Set legend in upper right
    ax.legend(legend_labels, loc="upper right")


MIN_BANDWIDTH = 1  # Ignore bandwidths smaller than 1 Hz
def compute_essential_bandwidth_fixed_threshold(y, sr, alpha=0.1):
    """Compute essential bandwidth using a fixed power threshold."""
    Y = np.fft.fft(y)
    freqs = np.fft.fftfreq(len(y), d=1/sr)
    power_spectrum = np.abs(Y[:len(Y)//2])**2  # Only take positive frequencies

    # Set threshold as a percentage of the max power
    threshold = alpha * np.max(power_spectrum)
    
    # Identify frequency indices above threshold
    valid_indices = np.where(power_spectrum >= threshold)[0]

    # If no frequencies exceed the threshold, return None
    if len(valid_indices) == 0:
        return None

    # Group contiguous frequency regions into separate bandwidths
    bandwidths = []
    start_idx = valid_indices[0]

    for i in range(1, len(valid_indices)):
        if valid_indices[i] != valid_indices[i-1] + 1:  # Discontinuity detected
            low_freq, high_freq = freqs[start_idx], freqs[valid_indices[i-1]]
            if high_freq - low_freq >= MIN_BANDWIDTH:  # Ignore small bandwidths
                bandwidths.append((low_freq, high_freq))
            start_idx = valid_indices[i]

    # Append last detected bandwidth if valid
    low_freq, high_freq = freqs[start_idx], freqs[valid_indices[-1]]
    if high_freq - low_freq >= MIN_BANDWIDTH:
        bandwidths.append((low_freq, high_freq))

    return bandwidths

def plot_frequency_spectrum(ax, y, sr, wav_file, alpha=0.1):
    """Plot the frequency spectrum and highlight essential bandwidth using a fixed threshold."""
    N = len(y)
    Y = np.fft.fft(y)
    freqs = np.fft.fftfreq(N, d=1/sr)
    power_spectrum = np.abs(Y[:N//2])**2  

    # Compute essential bandwidth using threshold method
    bandwidths = compute_essential_bandwidth_fixed_threshold(y, sr, alpha)

    # Plot full frequency spectrum
    ax.plot(freqs[:N//2], power_spectrum, color="blue", label="Full Spectrum")

    # Highlight the detected essential bandwidths
    if bandwidths:
        for low_freq, high_freq in bandwidths:
            ax.axvspan(low_freq, high_freq, color="red", alpha=0.3)

    # Prepare legend labels
    legend_labels = ["Full Spectrum"]
    if bandwidths:
        legend_labels += [f"BW: {low:.1f}-{high:.1f} Hz" for low, high in bandwidths]

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power")
    ax.legend(legend_labels, loc="upper right")
    ax.grid()
