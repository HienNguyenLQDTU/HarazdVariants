import os, sys, cv2, numpy as np
from multiprocessing import Pool
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # S4 root
SRC=sys.argv[1] if len(sys.argv)>1 else os.path.join(ROOT,"data/VOC/images")
DST=sys.argv[2] if len(sys.argv)>2 else os.path.join(ROOT,"out/hazegen_raw")
K=cv2.getStructuringElement(cv2.MORPH_RECT,(15,15))
def metrics(img):
    f=img.astype(np.float32)/255
    dark=cv2.erode(f.min(axis=2),K)
    n=max(1,int(dark.size*0.001)); idx=np.argsort(dark.ravel())[-n:]
    A=f.reshape(-1,3)[idx].mean(axis=0).max()  # atmospheric light
    A=max(A,0.3)
    t=1-0.95*cv2.erode((f/A).min(axis=2),K)     # DCP transmission
    t=np.clip(t,0.05,1)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    return dict(dark=dark.mean(), dens=1-t.mean(), sat=hsv[...,1].mean()/255, con=g.std(), bri=g.mean(), A=A)
def work(rel):
    s=cv2.imread(os.path.join(SRC,rel)); o=cv2.imread(os.path.join(DST,os.path.splitext(rel)[0]+".png"))
    a=metrics(s); b=metrics(o)
    return rel, a, b
if __name__=="__main__":
    L=[l.strip() for l in open(os.path.join(ROOT,"HazeGen/image_list_10845.txt")) if l.strip()]
    with Pool(os.cpu_count()) as p: R=p.map(work,L,chunksize=50)
    keys=["dark","dens","sat","con","bri","A"]
    with open(os.path.join(ROOT,"haze_stats.csv"),"w") as fh:
        fh.write("rel,split,"+",".join(f"src_{k}" for k in keys)+","+",".join(f"out_{k}" for k in keys)+"\n")
        for rel,a,b in R:
            fh.write(rel+","+rel.split("/")[0]+","+",".join(f"{a[k]:.5f}" for k in keys)+","+",".join(f"{b[k]:.5f}" for k in keys)+"\n")
    print("done",len(R))
