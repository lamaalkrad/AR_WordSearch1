
from ar_wordsearch.vision import *
from ar_wordsearch.live import Solver
from pathlib import Path
import json
import time

words = Path('words.txt').read_text().split()
truth = [
    ''.join(t.split())
    for t in Path('truth.txt').read_text(encoding='utf-8-sig').splitlines()
]

dest = Path('results')
dest.mkdir(exist_ok=True)

metrics = {}


# =====================================================
# 1. Accuracy Functions
# =====================================================

def string(s):
    return ''.join(ABC[i] for i in s.argmax(1))


def accuracy(pred, ref):
    assert len(pred) == len(ref)
    return sum(a == b for a, b in zip(pred, ref))


# =====================================================
# 2. Evaluate Original Examples
# =====================================================

for path, ref in zip(sorted(Path('examples').glob('*')), truth):

    g = cv.imread(str(path), 0)

    q, r, c, s, h = solve(g, *detect(g), words)

    metrics[path.stem] = [
        accuracy(string(s), ref),
        len(ref),
        [w for w in h if h[w]]
    ]

    print(metrics[path.stem])


# =====================================================
# 3. Prepare Filter Images
# =====================================================

base = cv.warpPerspective(
    g,
    matrix(q, r, c),
    (c * S, r * S)
)

rng = np.random.default_rng(42)

noisy = np.clip(
    base + rng.normal(0, 20, base.shape),
    0,
    255
).astype('uint8')

shadow = np.uint8(
    base * np.linspace(.24, 1, base.shape[1])
)

kernel = np.zeros((11, 11))
kernel[5] = 1 / 11


# =====================================================
# 4. Define Filters
# =====================================================

tests = {
    'Noise': lambda: noisy,

    'Gaussian': lambda: cv.GaussianBlur(
        noisy, (5, 5), 1
    ),

    'Median': lambda: cv.medianBlur(
        noisy, 3
    ),

    'Bilateral': lambda: cv.bilateralFilter(
        noisy, 7, 50, 5
    ),

    'Motion': lambda: cv.filter2D(
        base, -1, kernel
    ),

    'Otsu': lambda: cv.threshold(
        shadow, 0, 255, cv.THRESH_OTSU
    )[1],

    'Adaptive': lambda: 255 - binary(shadow)
}


# =====================================================
# 5. Evaluate Filters
# =====================================================

cm = np.zeros((26, 26), int)

metrics['filters'] = {}
metrics['errors'] = []

# Store filtered images for visualization
filter_images = {}

for name, fn in tests.items():

    start = time.perf_counter()

    for _ in range(10):
        im = fn()

    ms = (time.perf_counter() - start) * 100

    # Save filtered image for display
    filter_images[name] = im.copy()

    tiles = cells(im, r, c)

    predicted = string(recognize(tiles))

    metrics['filters'][name] = [
        round(ms, 3),
        round(cv.PSNR(base, im), 2),
        accuracy(string(recognize(tiles, False)), ref),
        accuracy(predicted, ref)
    ]

    for i, (real, pred) in enumerate(zip(ref, predicted)):

        cm[ABC.index(real), ABC.index(pred)] += 1

        if real != pred:
            metrics['errors'].append([
                name,
                i // c,
                i % c,
                real,
                pred
            ])


# =====================================================
# 6. Visualize Original vs Filtered Images
# =====================================================

print("\n========== FILTER VISUALIZATION ==========\n")

for name, filtered in filter_images.items():

    original_view = cv.cvtColor(
        base,
        cv.COLOR_GRAY2BGR
    )

    filtered_view = cv.cvtColor(
        filtered,
        cv.COLOR_GRAY2BGR
    )

    cv.putText(
        original_view,
        "Original Image",
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv.putText(
        filtered_view,
        name + " Filter",
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    comparison = np.hstack((
        original_view,
        filtered_view
    ))

    cv.imshow(
        "Filter Comparison",
        comparison
    )

    print("Showing:", name)
    print("Press any key for next filter, or Q to exit.")

    key = cv.waitKey(0) & 0xFF

    if key == ord('q'):
        break

cv.destroyAllWindows()


# =====================================================
# 7. Save Confusion Matrix
# =====================================================

np.savetxt(
    dest / 'confusion.csv',
    cm,
    fmt='%d',
    delimiter=',',
    header=','.join(ABC),
    comments=''
)


# =====================================================
# 8. Test Different Cell Sizes
# =====================================================

for px in (10, 14, 18, 22, 26, 32, 40):

    im = cv.resize(
        base,
        (px * c, px * r),
        interpolation=cv.INTER_AREA
    )

    metrics[f'cell {px}'] = accuracy(
        string(
            recognize(
                cells(
                    cv.resize(im, base.shape[::-1]),
                    r,
                    c
                )
            )
        ),
        ref
    )


# =====================================================
# 9. Test Different Tilt Angles
# =====================================================

for angle in (0, 20, 35, 45, 55, 65, 75):

    a = np.deg2rad(angle)

    x, y = np.float32([
        [-250, -250],
        [250, -250],
        [250, 250],
        [-250, 250]
    ]).T

    factor = 900 / (900 + x * np.sin(a))

    target = np.float32([
        640 + x * np.cos(a) * factor,
        360 + y * factor
    ]).T.copy()

    im = cv.warpPerspective(
        g,
        cv.getPerspectiveTransform(q, target),
        (1280, 720),
        borderValue=200
    )

    d = detect(im)

    metrics[f'tilt {angle}'] = (
        accuracy(string(solve(im, *d, words)[3]), ref)
        if d and d[1:] == (r, c)
        else 0
    )


# =====================================================
# 10. Test Tracking and Occlusion
# =====================================================

engine = Solver(words)

frames = []

for i in range(65):

    offset = np.float32([
        max(0, i - 10),
        0
    ])

    im = cv.warpPerspective(
        g,
        cv.getPerspectiveTransform(
            q,
            target * 0 + np.float32([
                [390, 110],
                [890, 110],
                [890, 610],
                [390, 610]
            ]) + offset
        ),
        (1280, 720),
        borderValue=200
    )

    if 35 <= i < 48:
        im[
            110:610,
            390 + i - 10:515 + i - 10
        ] = 80

    frame = cv.cvtColor(
        im,
        cv.COLOR_GRAY2BGR
    )

    t = time.perf_counter()

    out = engine.step(frame)

    fps = 1 / (time.perf_counter() - t)

    err = None

    if engine.state == 'TRACK':

        err = float(
            np.linalg.norm(
                engine.smooth
                - offset
                - np.float32([
                    [390, 110],
                    [890, 110],
                    [890, 610],
                    [390, 610]
                ]),
                axis=1
            ).mean()
        )

    frames.append([
        engine.state,
        fps,
        err
    ])

    if i == 40:
        cv.imwrite(
            'results/occlusion.png',
            out
        )


metrics['tracking'] = [
    round(float(np.median([f[1] for f in frames])), 2),
    engine.detections,
    sum(f[0] == 'TRACK' for f in frames),
    np.mean([f[2] for f in frames if f[2] != None]),
    sum(map(bool, engine.hits.values()))
]


# =====================================================
# 11. Save Evaluation Results
# =====================================================

(dest / 'metrics.json').write_text(
    json.dumps(metrics, indent=2)
)

metrics['errors'] = metrics['errors'][:6]


# =====================================================
# 12. Print Final Results
# =====================================================

print("\n========== EVALUATION RESULTS ==========\n")

print(
    json.dumps(
        metrics,
        indent=4,
        ensure_ascii=False,
        default=float
    )
)

print("\n========== EVALUATION FINISHED ==========\n")
