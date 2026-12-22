"""Import closure of Lean modules across the repository's packages: `python3 closure.py MODULE...`."""
import os,re,sys,collections
root=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
# package source roots: directory of each lakefile (and srcDir '..' for Properties/Proofs → security)
roots=set()
for dp,dn,fn in os.walk(root):
    if '.lake' in dp or '/tests/' in dp or '/experimental' in dp: dn[:]=[];continue
    if any(f.startswith('lakefile.') for f in fn): roots.add(dp)
roots.discard(root+'/security/Proofs'); roots.discard(root+'/security/Properties'); roots.add(root+'/security')
mod2file={}
for r in roots:
    for dp,dn,fn in os.walk(r):
        if '.lake' in dp: dn[:]=[];continue
        for f in fn:
            if f.endswith('.lean'):
                p=os.path.join(dp,f); m=os.path.relpath(p,r)[:-5].replace('/','.')
                mod2file[m]=p if r==root+'/security' else mod2file.get(m,p)
imp=re.compile(r'^\s*(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?([\w.]+)',re.M)
def imports(m):
    s=open(mod2file[m]).read()
    return [x for x in imp.findall(s) if x in mod2file]
def closure(starts):
    seen=set(); st=list(starts)
    while st:
        m=st.pop()
        if m in seen or m not in mod2file: continue
        seen.add(m); st+=imports(m)
    return seen
def lines(m): return sum(1 for _ in open(mod2file[m]))
if __name__=='__main__':
    for start in sys.argv[1:]:
        c=closure([start])
        bypkg=collections.Counter(); byln=collections.Counter()
        for m in c:
            k=os.path.relpath(mod2file[m],root).split('/')
            key='/'.join(k[:3]) if k[0]=='security' else '/'.join(k[:5])
            bypkg[key]+=1; byln[key]+=lines(m)
        print(f'== {start}: {len(c)} repo modules, {sum(byln.values())} lines')
        for k,v in sorted(byln.items(),key=lambda x:-x[1])[:14]: print(f'   {v:7d} lines {bypkg[k]:4d} files  {k}')

def path(a, pred):
    from collections import deque
    prev={a:None}; q=deque([a])
    while q:
        m=q.popleft()
        if pred(m):
            out=[]
            while m: out.append(m); m=prev[m]
            return out[::-1]
        for n in imports(m):
            if n not in prev: prev[n]=m; q.append(n)
