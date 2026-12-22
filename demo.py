from adaptive import *
import json
objects=[]
for i in range(648,652):
    frames=[]
    for b,e,d,m,path,std,p in adapt(i,.02,None,1):
        frames.append([m.round(5).tolist(),path,round(e,4),round(d,2),p.round(3).tolist()])
    objects.append([Y[i].round(5).tolist(),frames])
data=[U.round(6).tolist(),F.tolist(),objects]
Path('demo.html').write_text(Path('viewer.txt').read_text(encoding='utf-8-sig').replace('DATA_HERE',json.dumps(data)),encoding='utf8')
