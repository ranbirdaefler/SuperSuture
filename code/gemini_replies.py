"""Reads the parsed replies of Gemini 4 Carbon (Addendum J).

They are stored in outputs_gemini/ as G_<condition>_<video>_<blind name>.json, with four conditions: V, the model views the
video itself; W, 120 frames; M, video with the identifier blurred; F, the last three frames. The four answers to the
questions about the dataset are G_P_memory, G_P_forced_guess and G_P_recognise_<blind name>. The runner's own file names
(V_<blind name>.parsed.json) are read as well, with the videos looked up in blind_maps/.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPS = {'V': ('step1', 'step2'), 'W': ('frames120',), 'M': ('masked46b',), 'F': ('final3',)}


def replies(folder):
    """{(condition, video): reply}"""
    out = {}
    for f in sorted(Path(folder).glob('*.json')):
        part = f.name.split('.')[0].split('_')
        if part[0] == 'G' and part[1] in MAPS:
            out[part[1], part[2]] = json.loads(f.read_bytes())
        elif part[0] in MAPS and f.name.endswith('.parsed.json'):
            for m in MAPS[part[0]]:
                names = json.loads((ROOT / 'blind_maps' / f'{m}_blind_map.json').read_text())
                if part[1] in names:
                    out[part[0], names[part[1]]['video']] = json.loads(f.read_bytes())
    return out


def answers(folder):
    """The answers to the questions about the dataset: forced guesses, what it remembers, whether it recognises two videos."""
    out = {'forced': None, 'memory': None, 'recognise': {}}
    for f in sorted(Path(folder).glob('*P_*.json')):
        name = f.name.split('.')[0].removeprefix('G_')
        if f.name.endswith('.raw.json') or not name.startswith('P_'):
            continue
        j = json.loads(f.read_bytes())
        if name.startswith('P_recognise_'):
            out['recognise'][name[12:]] = j
        else:
            out[{'P_forced_guess': 'forced', 'P_memory': 'memory'}[name]] = j
    return out
