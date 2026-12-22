"""How far each point cited by Gemini 4 Carbon lies from the instruments (exploratory, 22 December 2026).

    python code/comment_distances.py <folder with tracks/ and pad/>

The measurement of Addendum A, which grounding_observations.csv holds for GPT-6.3, written anew and applied to outputs_gemini/.
(On GPT-6.3's comments this script gives ratios of 0.642 and 0.749, against 0.641 and 0.749 from the released file. They differ
in how windows at the end of a video are cut and shifted.) It needs the output of the instrument tracker
(tracks/aix_<video>.tracks.npz, pad/aix_<video>.pad.json), which is not part of this release, so the script shows the method. Its result, results/gemini_comment_distances.csv, is in the release. As for GPT-6.3,
only the 119 videos are used in which both instruments were tracked for at least half the recording.

dist                median distance in pixels (1920 x 1080) from the cited point to the nearer instrument tip in the cited time window
dist0               the same point at other times: median over 50 shifts of the window by 20 to 80% of the video
median_position_px  the video's median instrument position in place of the cited point, in the cited time window
mm_per_px           from the detected practice pad (empty where the pad was not found)
window_s            length of the cited time window
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_replies import replies

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = np.linspace(.2, .8, 50)
COLUMNS = ['video', 'item', 'val', 'dist', 'dist0', 'median_position_px', 'mm_per_px', 'window_s']


def nearer(point, a, b):
    return np.fmin(np.linalg.norm(a - point, axis=1), np.linalg.norm(b - point, axis=1))


def distances(folder, comments):
    """comments: {video: list of comments with t_start, t_end, x and y (0 to 1)}"""
    rows = []
    for v, listed in comments.items():
        z = np.load(folder / 'tracks' / f'aix_{v}.tracks.npz', allow_pickle=True)
        t, driver, forceps = z['t'], z['driver_pos_px'].astype(float), z['forceps_pos_px'].astype(float)
        usual = nearer(np.nanmedian(np.stack([driver, forceps]), axis=(0, 1)), driver, forceps)
        pad = json.loads((folder / 'pad' / f'aix_{v}.pad.json').read_text())
        mm = pad['mm_per_px'] if pad['ok'] else np.nan
        for o in listed:
            try:
                p = np.array([float(o['x']) * 1920, float(o['y']) * 1080]); a, b = float(o['t_start']), float(o['t_end'])
            except (KeyError, TypeError, ValueError):
                rows.append((v, o.get('item'), o.get('valence'), np.nan, np.nan, np.nan, mm, np.nan)); continue
            s = nearer(p, driver, forceps); m = (t >= a) & (t <= b)
            if m.any():
                other = np.nanmedian([np.nanmedian(np.roll(s, int(k * len(t)))[m]) for k in SHIFTS])
                rows.append((v, o.get('item'), o.get('valence'), np.nanmedian(s[m]), other, np.nanmedian(usual[m]), mm, b - a))
            else:
                rows.append((v, o.get('item'), o.get('valence'), np.nan, np.nan, np.nan, mm, b - a))
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == '__main__':
    got = replies(ROOT / 'outputs_gemini')
    x = pd.read_csv(ROOT / 'results' / 'per_video_126_model_and_tracks.csv').sort_values(['ext', 'VIDEO'])
    tracked = x.VIDEO[(x.cov_driver >= .5) & (x.cov_forceps >= .5)]          # both instruments for at least half the recording
    x = distances(Path(sys.argv[1]), {v: got['V', v]['observations'] for v in tracked})
    x.to_csv(ROOT / 'results' / 'gemini_comment_distances.csv', index=False)
    print(len(x), 'comments,', int(x[['dist', 'dist0']].notna().all(axis=1).sum()), 'with a measured distance, in', x.dropna(subset=['dist', 'dist0']).video.nunique(), 'videos')
