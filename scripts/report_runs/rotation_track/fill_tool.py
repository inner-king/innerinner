# 결과 상자를 채울 때 쓰는 계산. 판별 json에서 성공을 세고, 같은 시드끼리 정확 McNemar, Holm, Wilson, 피셔를 낸다.
# 쓰는 법: python fill_tool.py <정책 결과파일 머리>=<눈감은 결과 폴더> ...   또는 import 해서 쓴다
import json,glob,os,re,math,sys
from math import comb
def wilson(k,n,z=1.959964):
    p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return c-h,c+h
def mcnemar(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
def holm(ps):
    o=sorted(range(len(ps)),key=lambda i:ps[i]);out=[0]*len(ps);m=0
    for r,i in enumerate(o): m=max(m,min(1,(len(ps)-r)*ps[i]));out[i]=m
    return out
def fisher(a,n,b,m):
    K=a+b;N=n+m;f=lambda x:comb(n,x)*comb(m,K-x)/comb(N,K);p0=f(a)
    return min(1,sum(f(x) for x in range(max(0,K-m),min(n,K)+1) if f(x)<=p0*(1+1e-9)))
def basic(j):
    o=j['outcome'];d=o.get('dice') or {}
    return d.get('dice_basic',o.get('dice_basic',o.get('basic')))
def load(root):
    r={}
    for p in sorted(glob.glob(root+'/**/ep_*.json',recursive=True)):
        s=int(re.search(r'ep_0*(\d+)\.json$',p)[1]);j=json.load(open(p));r[s]=(bool(basic(j)),p,j)
    return r
def policy(head,bgs=('kitchen_mesh','kitchen_p1')):
    P=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'dice_paths.json')));r={}
    for k,p in P.items():
        f,bg,s=k.split('|')
        if f.startswith(head) and bg in bgs: r[int(s)]=(bool(basic(json.load(open(p)))) if p else False,p)
    return r
def pair(A,B):
    s=sorted(set(A)&set(B));b=sum(A[i][0] and not B[i][0] for i in s);c=sum(B[i][0] and not A[i][0] for i in s)
    return dict(n=len(s),A=sum(A[i][0] for i in s),B=sum(B[i][0] for i in s),only_A=b,only_B=c,p=mcnemar(b,c))
if __name__=='__main__':
    for h in('tofu_seed0_9bcf90f','tofu_seed1_9bcf90f'):
        r=policy(h);k=sum(v[0] for v in r.values());print(h,k,len(r),'%.0f–%.0f %%'%tuple(100*x for x in wilson(k,len(r))))
    print(pair(policy('tofu_seed0_9bcf90f'),policy('tofu_seed1_9bcf90f')),'Fisher',fisher(22,40,6,40))
    print('검산 McNemar(0,6)=0.03125',mcnemar(0,6),'holm',holm([.01,.04,.03]))
