import argparse
import json
from time import perf_counter,time_ns
from pathlib import Path
import cv2 as cv
import numpy as np
from .live import Source,Solver
from .vision import cell_map,templates

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',default='0')
    parser.add_argument('--words',default='words.txt')
    for flag in ('debug','mirror','headless'):
        parser.add_argument('--'+flag,action='store_true')
    args = parser.parse_args()
    words = list(dict.fromkeys(Path(args.words).read_text(encoding='utf-8-sig').upper().split()))
    if not 5<=len(words)<=10 or not all(w.isascii() and w.isalpha() for w in words):
        parser.error('Use 5 to 10 different English words')
    templates()
    src = Source(args.source)
    engine = Solver(words)
    dest = Path('results')
    dest.mkdir(exist_ok=True)
    rates = []
    last = perf_counter()
    if not args.headless:
        cv.namedWindow('Word Search',cv.WINDOW_NORMAL)
        cv.resizeWindow('Word Search',960,650)
    for name,frame in src:
        if args.mirror:
            frame = cv.flip(frame,1)
        if src.images:
            engine = Solver(words)
        out = engine.step(frame,src.images,args.debug)
        now = perf_counter()
        rates.append(1/max(now-last,1e-6))
        last = now
        engine.hud(out,np.median(rates[-30:]))
        if src.images:
            cv.imwrite(str(dest/(name+'.png')),out)
            data = dict(state=engine.state,words=engine.hits)
            if engine.state=='TRACK':
                data.update(rows=engine.r,cols=engine.c,cells=cell_map(engine.q,engine.r,engine.c,engine.top))
            (dest/(name+'.json')).write_text(json.dumps(data,indent=2))
            print(name,engine.state,[w for w in words if engine.hits[w]])
        if args.headless:
            continue
        cv.imshow('Word Search',out)
        pause = src.images
        while True:
            key = cv.waitKey(0 if pause else 1)&255
            if key in (27,ord('q')):
                cv.destroyAllWindows()
                print('Median FPS',np.median(rates))
                return
            if key==ord('s'):
                cv.imwrite(str(dest/f'snapshot_{time_ns()}.png'),frame)
            elif key==ord('r'):
                engine = Solver(words)
                break
            elif key==ord('d'):
                args.debug = not args.debug
            elif key==32:
                pause = not pause
            if not pause or key==ord('n'):
                break
    if rates:
        print('Median FPS',np.median(rates))

if __name__=='__main__':
    main()
