import os
from pydub import AudioSegment
import imageio_ffmpeg as ffmpeg

# Specify FFmpeg path
AudioSegment.converter = ffmpeg.get_ffmpeg_exe()
AudioSegment.ffprobe = ffmpeg.get_ffmpeg_exe()

# Specify the folder path
folder_path = r"C:\G400\5CCS2SAS\Group_Project\SAS_Group_project_Swallowing_sounds"  # Replace with your folder path
output_folder = os.path.join(folder_path, "converted_wav")

# Ensure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# Get all .m4a files
m4a_files = [f for f in os.listdir(folder_path) if f.endswith(".m4a")]

# Batch conversion
for m4a_file in m4a_files:
    input_path = os.path.join(folder_path, m4a_file)
    output_path = os.path.join(output_folder, os.path.splitext(m4a_file)[0] + ".wav")

    # Convert
    audio = AudioSegment.from_file(input_path, format="m4a")
    audio.export(output_path, format="wav")
    
    print(f"Conversion completed: {m4a_file} -> {output_path}")

print("Conversion completed!")
