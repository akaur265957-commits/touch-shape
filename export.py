from run import *
with open('shapes.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['id','split','family']+[f'r{j}' for j in range(N)])
    for i,y in enumerate(Y):
        out.writerow([i,'train' if i<600 else 'validation' if i<648 else 'test',groups[i],*y.round(8)])
