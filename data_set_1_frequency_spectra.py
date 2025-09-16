import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy.signal import resample
from data_set_1_utils import *

# Define sampling rates (High, Medium, Low)
sample_rates = [1600, 500, 110]  

# Pagination settings
num_signals = len(solid_signals)
page_index = 0  

# Create Matplotlib figure
fig, axes = plt.subplots(3, 1, figsize=(10, 12))
plt.subplots_adjust(bottom=0.2) 


def update_plot():
    """Update the current page with only frequency spectra at different sample rates."""
    signal = solid_signals[page_index]

    for j, sr in enumerate(sample_rates):
        if sr < fs:
            num_samples = int(len(signal) * (sr / fs))
            signal_resampled = resample(signal, num_samples)
        else:
            signal_resampled = signal

        plot_frequency_spectrum(axes[j], signal_resampled, sr)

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


axprev = plt.axes([0.3, 0.05, 0.15, 0.075])
btn_prev = Button(axprev, "Previous Page")
btn_prev.on_clicked(prev_page)

axnext = plt.axes([0.55, 0.05, 0.15, 0.075])
btn_next = Button(axnext, "Next Page")
btn_next.on_clicked(next_page)

update_plot()
plt.show()