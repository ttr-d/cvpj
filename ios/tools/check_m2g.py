"""Check the app's Swift port of the text repair (ios/LidarStylize/LidarStylize/M2g.swift) on this Mac.

Feeds textfix/release/test_vectors (4 frames, 3 text boxes, great_wave) to the Swift code and compares with
the Python reference:
  - stroke masks:  Swift vs textfix/src/strokes.py stroke_mask (same crop, same pixels)
  - output:        Swift vs test_vectors/common/m2g_<t>.png (written by textfix/release/reference_pipeline.py)

Usage (from the repo root; needs Xcode for swiftc, and OpenCV in the venv):
  ios/tools/.venv/bin/python ios/tools/check_m2g.py
"""
import os, sys, json, subprocess, tempfile
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
TV = os.path.join(REPO, 'textfix', 'release', 'test_vectors')
SWIFT = os.path.join(REPO, 'ios', 'LidarStylize', 'LidarStylize', 'M2g.swift')
sys.path.insert(0, os.path.join(REPO, 'textfix', 'src'))
from strokes import stroke_mask          # noqa: E402


def main():
    case = json.load(open(os.path.join(TV, 'cases.json')))
    H, W = case['size']
    tmp = tempfile.mkdtemp()
    exe = os.path.join(tmp, 'm2g_check')
    env = dict(os.environ)
    env.setdefault('DEVELOPER_DIR', '/Applications/Xcode.app/Contents/Developer')
    main_swift = os.path.join(tmp, 'main.swift')            # top-level code is only allowed in main.swift
    with open(os.path.join(HERE, 'm2g_check_main.swift')) as f, open(main_swift, 'w') as g:
        g.write(f.read())
    subprocess.run(['xcrun', 'swiftc', '-O', SWIFT, main_swift, '-o', exe], check=True, env=env)
    json.dump({'width': W, 'height': H, 'style': case['style'], 'frames': case['boxes']},
              open(os.path.join(tmp, 'meta.json'), 'w'))
    Ls = []
    for t in range(len(case['boxes'])):
        I = cv2.imread(os.path.join(TV, 'common', 'input_%d.png' % t))
        L = cv2.cvtColor(I.astype(np.float32) / 255., cv2.COLOR_BGR2Lab)[..., 0]
        Ls.append(L)
        L.astype(np.float32).tofile(os.path.join(tmp, 'L_%d.f32' % t))
        cv2.imread(os.path.join(TV, 'common', 'aesfa_%d.png' % t)).tofile(os.path.join(tmp, 'aesfa_%d.bgr' % t))
    out = subprocess.run([exe, tmp], check=True, capture_output=True, text=True).stdout
    if '--keep' in sys.argv:
        print('raw frames kept in', tmp)
    print(out, end='')

    print('Python reference stroke masks:')
    for t, boxes in enumerate(case['boxes']):
        for b in boxes:
            m, info = stroke_mask(Ls[t], np.asarray(b['quad'], np.float32), return_info=True)
            print('frame %d box %d: crop %d,%d-%d,%d  %s valid=%d dark=%d strokes=%d'
                  % (t, b['id'], *info['bbox'], info.get('method', ''), info['valid'], info.get('dark', 0), m.sum()))

    worst = 0
    for t in range(len(case['boxes'])):
        got = np.fromfile(os.path.join(tmp, 'out_%d.bgr' % t), np.uint8).reshape(H, W, 3).astype(int)
        want = cv2.imread(os.path.join(TV, 'common', 'm2g_%d.png' % t)).astype(int)
        aes = cv2.imread(os.path.join(TV, 'common', 'aesfa_%d.png' % t)).astype(int)
        d = np.abs(got - want)
        changed = np.abs(want - aes).max(-1) > 0
        worst = max(worst, int(d.max()))
        print('frame %d: Swift vs m2g_%d.png  max %d  mean %.3f levels  | pixels off by >2: %d  | pixels the repair changed: %d'
              % (t, t, d.max(), d.mean(), int((d.max(-1) > 2).sum()), int(changed.sum())))
    print('M2g port:', 'PASS' if worst <= 2 else 'CHECK (max difference %d levels)' % worst)


if __name__ == '__main__':
    main()
