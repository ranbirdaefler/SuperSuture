"""Extract one video's frames with the AIxSuture authors' preprocessing.extract_frames (5 fps, 270x480).

    python extract_one.py <code_dir> <video.mp4> <out_dir>

extract_frames walks a folder, so each video gets a temporary folder holding only a link to it; this lets the
videos run in parallel without changing what the function writes (out_dir/frames_5fps/<video id>/img_XXXXX.jpg).
"""
import os, sys, tempfile
code, video, out = sys.argv[1:4]
sys.path.insert(0, code)
from preprocessing import extract_frames
with tempfile.TemporaryDirectory() as t:
    os.symlink(os.path.abspath(video), os.path.join(t, os.path.basename(video)))
    extract_frames(t, out, 5)
