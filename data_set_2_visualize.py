from utils import *
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# Define sample rates for downsampling (High, Low)
sample_rates = [48000, 1600, 500]  

# Pagination settings
files_per_page = 1  # One file per page
num_pages = len(wav_files)  # Total pages (one per file)
page_index = 0  # Current page index

# Create figure with 2 rows (each row for a different sample rate)
fig, axes = plt.subplots(3, 1, figsize=(12, 8))
plt.subplots_adjust(bottom=0.2)  # Adjust for navigation buttons

def update_plot():
    """Update the visualization for the current page."""
    file_index = page_index % num_pages  # Get the current file index
    wav_file = wav_files[file_index]  # Get the corresponding file name
    file_path = os.path.join(folder_path, wav_file)  # Construct full file path

    for j, sr in enumerate(sample_rates):
        ax = axes[j]
        ax.clear()  # Clear the previous plot

        # Load the audio at the specified sample rate
        y, sr = load_audio(file_path, sr)
        swallow_indices = detect_swallowing(y)

        if swallow_indices is not None and len(swallow_indices) > 0:
            swallow_start_time = swallow_indices[0] / sr  # Convert index to time
            swallow_end_time = swallow_indices[-1] / sr
        else:
            swallow_start_time, swallow_end_time = None, None  # No swallowing detected

        # Compute SNR & Power
        snr, P_total = compute_snr(y, swallow_indices)

        # Plot waveform with SNR and power info
        plot_waveform(ax, y, sr, swallow_start_time, swallow_end_time, wav_file, snr, P_total)

    # Update title and redraw
    fig.suptitle(f"Page {page_index+1} / {num_pages} | File: {wav_file}", fontsize=14)
    fig.canvas.draw()


def next_page(event):
    """ Navigate to the next page (next audio file) """
    global page_index
    if page_index < num_pages - 1:
        page_index += 1
        update_plot()

def prev_page(event):
    """ Navigate to the previous page (previous audio file) """
    global page_index
    if page_index > 0:
        page_index -= 1
        update_plot()

# Create navigation buttons
axprev = plt.axes([0.3, 0.05, 0.15, 0.075])
btn_prev = Button(axprev, 'Previous Page')
btn_prev.on_clicked(prev_page)

axnext = plt.axes([0.55, 0.05, 0.15, 0.075])
btn_next = Button(axnext, 'Next Page')
btn_next.on_clicked(next_page)

# Initialize and display first page
update_plot()
plt.show()
