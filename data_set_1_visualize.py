import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy.signal import resample
from data_set_1_utils import *

# Define sampling rates (High, Medium, Low)
sample_rates = [1600, 500, 160]  

# Pagination settings
num_signals = len(solid_signals)
page_index = 0  

# Create Matplotlib figure
fig, axes = plt.subplots(3, 1, figsize=(10, 12))
plt.subplots_adjust(bottom=0.2) 

def update_plot():
    """Update the current page, displaying one signal at three different sampling rates with non-noise regions highlighted."""
    signal = solid_signals[page_index]
    time_full = np.arange(len(signal)) / fs

    # Detect non-noise regions only at the highest sampling rate
    non_noise_events_full = detect_non_noise(signal, fs)

    for j, sr in enumerate(sample_rates):
        ax = axes[j]

        # **Resample signal**
        if sr < fs:
            num_samples = int(len(signal) * (sr / fs))
            signal_resampled = resample(signal, num_samples)
            time_resampled = np.linspace(0, time_full[-1], num_samples)

            # Convert non-noise event indices to the new sampling rate
            non_noise_events = [(int(start * sr / fs), int(end * sr / fs)) for start, end in non_noise_events_full] if non_noise_events_full else None
        else:
            signal_resampled = signal
            time_resampled = time_full
            non_noise_events = non_noise_events_full

        # Compute SNR and total power
        snr, P_total = compute_snr(signal_resampled, non_noise_events)

        # Call plot function
        plot_waveform(ax, time_resampled, signal_resampled, non_noise_events, sr, snr, P_total)

    fig.suptitle(f"Page {page_index+1} / {num_signals} | Solid Swallowing Signal {page_index+1}", fontsize=14)
    fig.canvas.draw()

def next_page(event):
    """Go to the next page (next swallowing signal)."""
    global page_index
    if page_index < num_signals - 1:
        page_index += 1
        update_plot()

def prev_page(event):
    """Go to the previous page (previous swallowing signal)."""
    global page_index
    if page_index > 0:
        page_index -= 1
        update_plot()

# Create navigation buttons
axprev = plt.axes([0.3, 0.05, 0.15, 0.075])
btn_prev = Button(axprev, "Previous Page")
btn_prev.on_clicked(prev_page)

axnext = plt.axes([0.55, 0.05, 0.15, 0.075])
btn_next = Button(axnext, "Next Page")
btn_next.on_clicked(next_page)

update_plot()
plt.show()
