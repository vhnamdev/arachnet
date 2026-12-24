import json,sys,collections
d=collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l)
        if r['training_runs']>=8192: d[r['tag'],r['method'],r['copy'],r['scored_on']][r['seed']].append(r['success'])
for k,v in sorted(d.items()):
    if k[3]!='hunt' and '-a' not in sys.argv and k[2]!='steady': continue
    m={s:round(100*sum(x)/len(x),1) for s,x in sorted(v.items())}; print(*k,m,'mean',round(sum(m.values())/len(m),1),'min',min(m.values()))
