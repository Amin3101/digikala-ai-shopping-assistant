import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.text_processing import normalize_text

LABELS = ['recommended', 'not_recommended', 'no_idea']


def bucket(prefix, key):
    return int.from_bytes(hashlib.blake2b((prefix + key).encode(), digest_size=8).digest(), 'big') % 10000


def load(path, fraction):
    splits = {k: ([], []) for k in ('train', 'validation', 'test')}
    counts = Counter(); seen_ids = set(); seen_text = set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        needed = {'id','product_id','recommendation_status','body','title'}
        if not needed.issubset(reader.fieldnames or []): raise ValueError(f'Missing columns: {needed-set(reader.fieldnames or [])}')
        for r in reader:
            counts['rows_read'] += 1
            rid, pid, label = r['id'], r['product_id'], r['recommendation_status']
            if not rid or not pid or label not in LABELS: continue
            if bucket('sample:', rid) >= fraction*10000 or rid in seen_ids: continue
            text = normalize_text(' '.join(filter(None,[r['title'],r['body']])))
            if not text or text in seen_text: continue
            seen_ids.add(rid); seen_text.add(text)
            b = bucket('split:',pid); key = 'train' if b<7000 else 'validation' if b<8500 else 'test'
            splits[key][0].append(text); splits[key][1].append(label)
    return splits,counts


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('csv',type=Path)
    ap.add_argument('--fraction',type=float,default=.02); ap.add_argument('--out',type=Path,default=Path('prediction-run'))
    a=ap.parse_args()
    if not .0001 <= a.fraction <= 1: ap.error('fraction must be in [0.0001,1]')
    if a.out.exists(): ap.error('Use a new output directory to avoid overwriting a run.')
    start=perf_counter(); splits,counts=load(a.csv,a.fraction)
    support={k:dict(Counter(y)) for k,(_,y) in splits.items()}
    if any(set(c)!=set(LABELS) for c in support.values()): ap.error(f'Each split needs all three labels; increase sample: {support}')
    x,y=splits['train']; xv,yv=splits['validation']; xt,yt=splits['test']
    best=None; high=-1; validation={}; winner=None
    for c in (.3,1.0):
        pipe=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=80000,sublinear_tf=True),LinearSVC(C=c,class_weight='balanced',dual='auto',random_state=42,max_iter=4000))
        pipe.fit(x,y); s=f1_score(yv,pipe.predict(xv),labels=LABELS,average='macro',zero_division=0); validation[c]=s
        if s>high: best,high,winner=pipe,s,c
    pred=best.predict(xt); majority=Counter(y).most_common(1)[0][0]
    report={'fraction':a.fraction,'counts':counts,'support':support,'validation_macro_f1':validation,'chosen_C':winner,'majority_test_macro_f1':f1_score(yt,[majority]*len(yt),labels=LABELS,average='macro',zero_division=0),'test_macro_f1':f1_score(yt,pred,labels=LABELS,average='macro',zero_division=0),'test_report':classification_report(yt,pred,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix_labels':LABELS,'confusion_matrix':confusion_matrix(yt,pred,labels=LABELS).tolist(),'elapsed_seconds':perf_counter()-start}
    a.out.mkdir(parents=True); joblib.dump(best,a.out/'model.joblib'); result=json.dumps(report,ensure_ascii=False,indent=2);(a.out/'metrics.json').write_text(result,encoding='utf8');print(result)

if __name__=='__main__': main()
