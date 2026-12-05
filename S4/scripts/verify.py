"""Check HazeGen outputs against the image list.
  python verify.py LIST SRC DST            -> prints number of missing outputs (existence only)
  python verify.py LIST SRC DST --deep     -> also decodes each output, checks size == source,
                                              deletes invalid ones, prints missing count after cleanup
"""
import os, sys, cv2
lst, src, dst = sys.argv[1:4]
deep = "--deep" in sys.argv
names = [l.strip() for l in open(lst) if l.strip()]
missing = 0
for rel in names:
    out = os.path.join(dst, os.path.splitext(rel)[0] + ".png")
    if not os.path.exists(out):
        missing += 1
        continue
    if deep:
        a = cv2.imread(out)
        b = cv2.imread(os.path.join(src, rel))
        if a is None or b is None or a.shape != b.shape:
            print("INVALID", rel, file=sys.stderr)
            os.remove(out)
            missing += 1
print(missing)
