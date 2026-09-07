import os
import glob
import time
import subprocess
import shutil
import streamlit as st

# Default paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT_DIR = os.path.join(PROJECT_ROOT, "data", "DeepPCB", "PCBData")
DEFAULT_JPG2PNG_DIR = os.path.join(PROJECT_ROOT, "data", "DeepPCB", "PCBData", "jpg2png")
DEFAULT_TOOL_PATH = os.path.join(PROJECT_ROOT, "tools", "jpeg2png_1.02_x64.exe")

st.set_page_config(
    page_title="JPG to PNG Converter",
    page_icon= "🔄",
    layout="wide"
)

st.header("Batch JPG to PNG Converter")

col_tool_1, col_tool_2 = st.columns(2)
input_root_dir = col_tool_1.text_input("Input Directory (Recursive Search)", DEFAULT_ROOT_DIR, key="jpg2png_in")
output_root_dir = col_tool_2.text_input("Output Directory", DEFAULT_JPG2PNG_DIR, key="jpg2png_out")

tool_path = st.text_input("Path to jpeg2png tool", DEFAULT_TOOL_PATH)

overwrite = st.checkbox("Overwrite existing files", value=False)

if st.button("🚀 Start Conversion"):
    if not os.path.exists(tool_path):
        st.error(f"Tool not found at: {tool_path}")
    elif not os.path.exists(input_root_dir):
        st.error(f"Input directory not found: {input_root_dir}")
    else:
        # Find files
        jpg_files = glob.glob(os.path.join(input_root_dir, "**", "*.jpg"), recursive=True)
        jpeg_files = glob.glob(os.path.join(input_root_dir, "**", "*.jpeg"), recursive=True)
        all_files = jpg_files + jpeg_files

        if not all_files:
            st.warning("No .jpg or .jpeg files found in the input directory.")
        else:
            st.info(f"Found {len(all_files)} JPG/JPEG files.")
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            success_count = 0
            error_count = 0
            skipped_count = 0
            
            start_time = time.time()
            process_start_time = None
            processed_count_for_eta = 0
            
            for i, jpg_path in enumerate(all_files):
                try:
                    # Calculate relative path to maintain structure
                    rel_path = os.path.relpath(jpg_path, input_root_dir)
                    # Construct output path
                    png_rel_path = os.path.splitext(rel_path)[0] + ".png"
                    output_path = os.path.join(output_root_dir, png_rel_path)
                    
                    # Check if exists
                    if os.path.exists(output_path) and not overwrite:
                        skipped_count += 1
                        progress_bar.progress((i + 1) / len(all_files))
                        status_text.text(f"Skipping {i + 1}/{len(all_files)}: {os.path.basename(jpg_path)}")
                        continue

                    if process_start_time is None:
                        process_start_time = time.time()

                    # Create output directory
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    
                    # Run tool
                    cmd = [tool_path, jpg_path]
                    # Suppress output to keep console clean, or capture it
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    
                    if result.returncode == 0:
                        # Check for expected output file in source dir (assuming tool outputs to source dir)
                        expected_png_in_src = os.path.splitext(jpg_path)[0] + ".png"
                        
                        if os.path.exists(expected_png_in_src):
                            # Move to destination (overwrite if exists)
                            if os.path.exists(output_path):
                                os.remove(output_path)
                            shutil.move(expected_png_in_src, output_path)
                            success_count += 1
                        else:
                            error_count += 1
                    else:
                        error_count += 1
                    
                    processed_count_for_eta += 1

                except Exception as e:
                    error_count += 1
                    print(f"Error processing {jpg_path}: {e}")
                
                # Calculate ETA
                if processed_count_for_eta > 0:
                    elapsed_proc = time.time() - process_start_time
                    avg_time = elapsed_proc / processed_count_for_eta
                    remaining_files = len(all_files) - (i + 1)
                    eta_seconds = int(avg_time * remaining_files)
                    eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
                else:
                    eta_str = "Calculating..."

                # Update progress
                progress_bar.progress((i + 1) / len(all_files))
                status_text.text(f"Processing {i + 1}/{len(all_files)} | ETA: {eta_str} | {os.path.basename(jpg_path)}")
            
            total_time = time.time() - start_time
            status_text.success(f"Conversion finished in {total_time:.2f}s! Success: {success_count}, Skipped: {skipped_count}, Errors: {error_count}")
