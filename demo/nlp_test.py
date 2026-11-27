"""Run from p3: python -m demo.nlp_test [--llm]. No network unless --llm."""
import argparse
import sqlite3
from src.analytics import answer
from src.config import ROOT_DIR
from src.model import plan

                                                                                       
                                                                                      
CASES = [
 ('252058','ایراد این محصول چیست؟','weakness','9897229'),
 ('252058','نقطه ضعفش چی بوده؟','weakness','9897229'),
 ('252058','کجای کار تو ذوق خریدار زده؟','weakness','9897229'),
 ('252058','از چه چیزی راضی بودند؟','strength','9897229'),
 ('252058','کدوم بخش تجربه براشون خوشایند بوده؟','strength','9897229'),
 ('252058','ارزش خرید دارد؟','value','53672599 9897229'),
 ('252058','تهش بخرمش یا نه؟','value','53672599 9897229'),
 ('3331597','کیفیت چطور بوده؟','کیفیت','38074516'),
 ('3331597','درباره بسته‌بندی چه گفتند؟','بسته بندی','38074516'),
 ('3331329','از رنگش چی گفتن؟','رنگ','18628562'),
 ('3331597','دوامش چطوره؟','دوام',''),
 ('3331597','بعد دو ماه هنوز کار می‌کنه؟','دوام',''),
 ('3331329','به موقع به دستشون رسید؟','ارسال',''),
 ('3331329','قیمتش از نظر مردم چطور بود؟','قیمت',''),
 ('3331597','سایزش مناسب بود؟','اندازه',''),
]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--llm',action='store_true');a=parser.parse_args()
    db=sqlite3.connect((ROOT_DIR/'processed/assistant.db').as_uri()+'?mode=ro',uri=True)
    if {x[0] for x in db.execute('select id from review limit 6')} != {'9897229','53672599','38074516','18628562','53301258'}:
        raise SystemExit('Build the five-review demo database first.')
    scores={'rules':0, 'llm':0} if a.llm else {'rules':0}
    errors=0
    for n,(pid,q,intent,gold) in enumerate(CASES,1):
        print(f'\n{n:02} | {pid} | {q}\n  Expected: {intent} | IDs: {gold or "none (abstain)"}')
        for label in (['rules','llm'] if a.llm else ['rules']):
            try: query=plan(q) if label=='llm' else q
            except (ValueError, KeyError, IndexError, TypeError, OSError) as e:
                errors+=1
                print(f'  llm: ERROR ({type(e).__name__}: {e}); no result for this case')
                continue
            result=answer(db,pid,query); ev=result['شواهد']; ids={str(r.get('review_id',r.get('id'))) for r in ev};passed=ids==set(gold.split());scores[label]=scores.get(label,0)+passed
            print(f"  {label}: {query} → {result['پاسخ']} | IDs: {', '.join(sorted(ids)) or 'none'} | evidence IDs {'PASS' if passed else 'FAIL'}")
            for r in ev: print('    ',r.get('quote',r.get('status','')))
    db.close();print('\nExact evidence-ID matches:',', '.join(f'{k}: {v}/{len(CASES)}' for k,v in scores.items()))
    if a.llm: print(f'Planner errors: {errors}/{len(CASES)} (included as non-matches above)')
    print('Manually check the interpreted question and answer too: matching IDs alone does not establish understanding.')

if __name__=='__main__': main()
