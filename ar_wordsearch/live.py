from time import perf_counter
from pathlib import Path
import cv2 as cv
import numpy as np
from .vision import S, matrix, project, detect, solve, cells, recognize, candidates, search, binary

COLORS = [(55,200,255),(255,179,71),(85,240,94),(246,125,240),(80,95,255),
          (224,235,50),(20,150,255),(255,120,125),(130,255,190),(160,130,255)]

class Source:
    def __init__(self,src):
        p = Path(src)
        self.images = p.is_dir() or p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp')
        if self.images:
            self.files = sorted(f for f in p.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png','.bmp')) if p.is_dir() else [p]
        else:
            self.cap = cv.VideoCapture(int(src) if src.isdigit() else src)
            if not self.cap.isOpened():
                raise RuntimeError('Cannot open '+src)
            if src.isdigit():
                self.cap.set(3,1280)
                self.cap.set(4,720)

    def __iter__(self):
        if self.images:
            for f in self.files:
                frame = cv.imread(str(f))
                if frame is not None:
                    yield f.stem,frame
        else:
            try:
                while True:
                    ok,frame = self.cap.read()
                    if not ok:
                        break
                    yield 'video',frame
            finally:
                self.cap.release()

def layer(r,c,hits):
    canvas = np.zeros((r*S,c*S,3),np.uint8)
    for color,paths in zip(COLORS,hits.values()):
        for hit in paths:
            ends = [(x*S+S//2,y*S+S//2) for y,x in hit['cells'][::max(1,len(hit['cells'])-1)]]
            cv.line(canvas,ends[0],ends[-1],color,S//2,cv.LINE_AA)
    return canvas

def draw(frame,canvas,H,hidden=None):
    if hidden is not None:
        canvas = canvas.copy()
        canvas[cv.resize(hidden,canvas.shape[1::-1],interpolation=cv.INTER_NEAREST)>0]=0
    overlay = cv.warpPerspective(canvas,np.linalg.inv(H),frame.shape[1::-1])
    out = frame.copy()
    cv.copyTo(cv.addWeighted(frame,.54,overlay,.46,0),cv.cvtColor(overlay,cv.COLOR_BGR2GRAY),out)
    return out

class Solver:
    def __init__(self,words):
        self.words = words
        self.state = 'SEARCH'
        self.hits = dict.fromkeys(words,[])
        self.count = self.detections = self.stable = 0
        self.err = 0.
        self.votes = []
        self.times = {}

    def seed(self,g):
        mask = np.zeros_like(g)
        cv.fillConvexPoly(mask,np.int32(self.q),255)
        self.points = cv.goodFeaturesToTrack(g,160,.015,10,mask=mask)

    def follow(self,g):
        if self.points is None or len(self.points)<12:
            return False
        pts,status,e = cv.calcOpticalFlowPyrLK(self.prev,g,self.points,None,winSize=(21,21),maxLevel=3)
        ok = ((status==1)&(e<32)).ravel()
        if ok.sum()<12:
            return False
        a,b = self.points[ok,0],pts[ok,0]
        M,inliers = cv.findHomography(a,b,cv.RANSAC,3)
        if M is None or inliers.sum()<max(12,.55*len(a)):
            return False
        use = inliers.ravel()>0
        self.err = np.linalg.norm(project(a[use],M)-b[use],axis=1).mean()
        new = project(self.q,M)
        if self.err>2 or not cv.isContourConvex(new) or cv.contourArea(new)<g.size*.015:
            return False
        speed = np.linalg.norm(new-self.q,axis=1).mean()
        self.stable = self.stable+1 if speed<4 else 0
        self.q = new
        self.smooth += (.9 if speed>2 else .45)*(new-self.smooth)
        self.points = b[use,None,:]
        if len(self.points)<50 or self.count%20==0:
            self.seed(g)
        return True

    def step(self,frame,still=False,debug=False):
        start = perf_counter()
        self.count += 1
        g = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        t1 = perf_counter()
        if self.state=='LOST':
            self.state='SEARCH'
        if self.state=='SEARCH':
            self.detections += 1
            d = detect(g)
            if d:
                self.q,self.r,self.c = d
                self.smooth = self.q.copy()
                self.state = 'LOCK'
                self.stable = 0
                self.votes.clear()
                self.seed(g)
        elif not self.follow(g):
            self.state='LOST'
        self.prev = g
        t2 = perf_counter()
        hidden = None
        if self.state in ('LOCK','READ','TRACK'):
            r,c = self.r,self.c
            warp = cv.warpPerspective(g,matrix(self.q,r,c),(c*S,r*S))
            sharp = cv.Laplacian(warp,cv.CV_32F).var()>55
            if self.state=='TRACK':
                diff = cv.absdiff(binary(warp),self.ref)
                ink = cv.resize(self.ref,(c,r),interpolation=cv.INTER_AREA)
                change = cv.resize(diff,(c,r),interpolation=cv.INTER_AREA)
                hidden = np.uint8((change>36) | (change>.85*ink))
                if sharp and self.stable>=2 and hidden.mean()>.43:
                    self.state='LOST'
            elif still or (sharp and self.stable>=2):
                self.state='READ'
                self.votes.append(warp)
                if still or len(self.votes)>=3:
                    q,a,b,s,h = solve(g,self.q,r,c,self.words)
                    k = np.linalg.norm(self.q-q[0],axis=1).argmin()
                    self.smooth = np.roll(self.smooth,-k,0)
                    self.q,self.r,self.c = q,a,b
                    self.ref = binary(np.ascontiguousarray(np.rot90(warp,k)))
                    if not still:
                        avg = np.mean([recognize(cells(np.ascontiguousarray(np.rot90(v,k)),a,b)) for v in self.votes],axis=0)
                        if np.any(avg.argmax(1)!=s.argmax(1)):
                            h = search(candidates(avg),a,b,self.words)
                        s = avg
                    self.top = candidates(s)
                    self.hits = h
                    self.canvas = layer(a,b,h)
                    self.state='TRACK'
        t3 = perf_counter()
        out = frame.copy()
        if self.state=='TRACK':
            out = draw(frame,self.canvas,matrix(self.smooth,self.r,self.c),hidden)
        else:
            self.hits = dict.fromkeys(self.words,[])
        if debug and self.state in ('LOCK','READ','TRACK'):
            cv.polylines(out,[np.int32(self.q)],True,(0,255,0),2)
            if self.points is not None:
                for p in np.int32(self.points[:,0]):
                    cv.circle(out,p,2,(0,80,255),-1)
        self.times = dict(pre=t1-start,pose=t2-t1,read=t3-t2,draw=perf_counter()-t3)
        return out

    def hud(self,out,fps):
        w = out.shape[1]
        scale = min(.55,w/1430)
        cv.rectangle(out,(0,0),(w,48),(22,22,22),-1)
        info = f'{self.state}  {fps:.1f} FPS  '+ ' '.join(f'{k} {v*1000:.1f}ms' for k,v in self.times.items())+f'  LK {self.err:.2f}px'
        cv.putText(out,info,(6,18),0,scale,(255,255,255),1,cv.LINE_AA)
        x = 6
        for color,(word,h) in zip(COLORS,self.hits.items()):
            label = word+('?' if h and h[0]['uncertain'] else '')
            cv.putText(out,label,(x,40),0,scale,color if h else (145,145,145),1,cv.LINE_AA)
            x += cv.getTextSize(label,0,scale,1)[0][0]+12


