import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from data_set_2_utils import *

# Define sample rates (High, Medium, Low)
sample_rates = [48000, 1600, 500]  

# Pagination settings
num_pages = len(wav_files)  # Total pages (one per file)
page_index = 0  # Current page index

# Create figure with 3 rows (each row corresponds to a different sample rate)
fig, axes = plt.subplots(3, 1, figsize=(12, 8))
plt.subplots_adjust(bottom=0.2)  # Adjust layout for buttons

def update_plot():
    """Update the frequency spectrum plots for the current page."""
    file_index = page_index % num_pages  # Get current file index
    wav_file = wav_files[file_index]  # File name
    file_path = os.path.join(folder_path, wav_file)  # Full path

    for j, sr in enumerate(sample_rates):
        ax = axes[j]
        ax.clear()  # Clear previous plot

        # Load audio at the given sample rate
        y, sr = load_audio(file_path, sr)

        # Plot frequency spectrum with essential bandwidth detection
        plot_frequency_spectrum(ax, y, sr, wav_file)

    # Update title and redraw
    fig.suptitle(f"Page {page_index+1} / {num_pages} | File: {wav_file}", fontsize=14)
    fig.canvas.draw()

def next_page(event):
    """Navigate to the next page (next audio file)."""
    global page_index
    if page_index < num_pages - 1:
        page_index += 1
        update_plot()

def prev_page(event):
    """Navigate to the previous page (previous audio file)."""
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

# Initialize and display the first page
update_plot()
plt.show()
