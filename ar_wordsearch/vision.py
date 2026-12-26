import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from string import ascii_uppercase as ABC
from functools import lru_cache

S = 40
DIRS = [(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j]

def project(points, H):
    return cv.perspectiveTransform(np.float32(points).reshape(1,-1,2), H)[0]

def matrix(q, rows, cols):
    w,h = cols*S,rows*S
    return cv.getPerspectiveTransform(np.float32(q),np.float32([[0,0],[w,0],[w,h],[0,h]]))

def binary(g):
    return cv.adaptiveThreshold(g,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,31,9)

def period(profile):
    # Compare ink at the expected centres and gaps for each possible count.
    x = (np.arange(len(profile))+.5)/len(profile)
    return max((float(-np.cos(2*np.pi*n*x)@profile/(profile.sum()+1)),n) for n in range(8,17))

def detect(g):
    scale = min(1,800/max(g.shape))
    small = cv.resize(g,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    contours = cv.findContours(binary(small),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
    best, result = .38,None
    for cnt in contours:
        if cv.contourArea(cnt)<small.size*.025:
            continue
        p = cv.approxPolyDP(cnt,.025*cv.arcLength(cnt,True),True)
        if len(p)!=4 or not cv.isContourConvex(p):
            continue
        q = p[:,0].astype('float32')/scale
        x,y = (q-q.mean(0)).T
        q = q[np.argsort(np.arctan2(y,x))]
        q = np.roll(q,-q.sum(1).argmin(),0)
        cv.cornerSubPix(g,q,(4,4),(-1,-1),(3,20,.02))
        b = binary(cv.warpPerspective(g,matrix(q,10,10),(400,400)))
        b[:7]=b[-7:]=0
        b[:,:7]=b[:,-7:]=0
        # Remove long internal grid lines.
        for size in [(75,1),(1,75)]:
            b = cv.subtract(b,cv.morphologyEx(b,cv.MORPH_OPEN,np.ones(size,np.uint8)))
        a,r = period(b.sum(1).astype(float))
        d,c = period(b.sum(0).astype(float))
        fill = cv.resize(b,(c,r),interpolation=cv.INTER_AREA)
        score = a+d
        if min(a,d)>.11 and np.mean((fill>4)&(fill<135))>.76 and score>best:
            best,result = score,(q,r,c)
    return result

def glyph(a):
    x,y,w,h = cv.boundingRect(a)
    if not h:
        return np.zeros(576,np.float32),0.
    z = cv.resize(a[y:y+h,x:x+w],(24,24),interpolation=cv.INTER_AREA).astype('float32')
    z -= z.mean()
    return z.flatten()/(cv.norm(z)+1e-6),w/h

@lru_cache(None)
def templates():
    data = []
    for name in ['arialbd','verdanab','tahomabd','calibrib','arial','verdana','timesbd','consolab']:
        try:
            font = ImageFont.truetype(name+'.ttf',48)
        except OSError:
            continue
        for ch in ABC:
            im = Image.new('L',(90,90))
            ImageDraw.Draw(im).text((8,5),ch,font=font,fill=255)
            data.append(glyph(np.asarray(im)))
    for f in [0,2,3,4]:
        for ch in ABC:
            im = np.zeros((90,90),np.uint8)
            cv.putText(im,ch,(5,65),f,2,255,4,cv.LINE_AA)
            data.append(glyph(im))
    return tuple(np.float32(t) for t in zip(*data))

def cells(warp,r,c):
    b = binary(warp)
    tiles = b.reshape(r,S,c,S).transpose(0,2,1,3).reshape(-1,S,S)
    out = []
    for tile in tiles:
        _,labels,stats,_ = cv.connectedComponentsWithStats(tile[4:-4,4:-4])
        if len(stats)>1:
            tile = np.uint8(labels==1+stats[1:,4].argmax())*255
        out.append(tile)
    return out

def recognize(tiles,aspect=True):
    t,ratio = templates()
    x,w = map(np.float32,zip(*(glyph(a) for a in tiles)))
    scores = cv.gemm(x,t,1,None,0,flags=cv.GEMM_2_T)
    if aspect:
        scores -= .32*np.abs(w[:,None]-ratio)
    result = scores.reshape(len(x),-1,26).max(1)
    result[(w>0)&(w<.39),ABC.index("I")] = .98
    return result

def candidates(scores):
    return [[(ABC[k],round(float(row[k]),4)) for k in row.argsort()[-3:][::-1]] for row in scores]

def search(top,r,c,words):
    found = {}
    for word in words:
        hits = {}
        for i in range(r):
            for j in range(c):
                if word[0] not in dict(top[i*c+j]):
                    continue
                for u,v in DIRS:
                    if not (0<=i+u*(len(word)-1)<r and 0<=j+v*(len(word)-1)<c):
                        continue
                    path = tuple((i+k*u,j+k*v) for k in range(len(word)))
                    errors = 0
                    for ch,(y,x) in zip(word,path):
                        options = top[y*c+x]
                        first,conf = options[0]
                        if first!=ch:
                            alt = dict(options).get(ch,-2)
                            errors += 1
                            if conf>.92 or alt<.43 or conf-alt>.14 or errors>min(2,len(word)//3):
                                break
                    else:
                        hits[min(path,path[::-1])] = dict(start=path[0],direction=(u,v),cells=path,uncertain=bool(errors))
        exact = [h for h in hits.values() if not h['uncertain']]
        found[word] = exact or list(hits.values())
    return found

def solve(g,q,r,c,words):
    warp = cv.warpPerspective(g,matrix(q,r,c),(c*S,r*S))
    tiles = cells(warp,r,c)
    def trial(k):
        a,b = (c,r) if k%2 else (r,c)
        order = np.rot90(np.arange(r*c).reshape(r,c),k).flat
        scores = recognize([np.ascontiguousarray(np.rot90(tiles[i],k)) for i in order])
        hits = search(candidates(scores),a,b,words)
        key = (sum(bool(h) and not h[0]['uncertain'] for h in hits.values()),sum(map(bool,hits.values())),scores.max(1).mean())
        return key,(np.roll(q,-k,0),a,b,scores,hits)
    return max(map(trial,range(4)),key=lambda t:t[0])[1]

def cell_map(q,r,c,top):
    inv = np.linalg.inv(matrix(q,r,c))
    centers = project([((j+.5)*S,(i+.5)*S) for i in range(r) for j in range(c)],inv)
    return [dict(row=i,col=j,center=centers[i*c+j].tolist(),top3=top[i*c+j],
                 neighbors=[(i+y,j+x) for y,x in DIRS if 0<=i+y<r and 0<=j+x<c])
            for i in range(r) for j in range(c)]

