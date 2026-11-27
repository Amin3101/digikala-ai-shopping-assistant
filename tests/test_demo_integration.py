import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.assistant import build
from src.analytics import answer, compare, manager
from src.product_search import ProductSearchEngine


class Demo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.path=Path(cls.tmp.name)/'db'
        demo=Path(__file__).resolve().parents[1]/'demo'
        build(cls.path,demo/'products.csv',demo/'comments.csv');cls.db=sqlite3.connect(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.db.close();cls.tmp.cleanup()

    def test_search(self):
        e=ProductSearchEngine(self.path)
        try: self.assertEqual(set(e.search('برس ریمل زیر ۱۰ هزار تومان',limit=2,relax=False).id),{'3331329','3331597'})
        finally: e.close()

    def test_evidence(self):
        r=answer(self.db,'252058','ایرادهای پرتکرار چیست؟')['شواهد'][0]
        self.assertEqual((r['review_id'],r['mentions'],r['quote']),('9897229',1,'بسته بندی جالبی نداشت'))

    def test_topic(self):
        self.assertEqual(answer(self.db,'3331597','کیفیت چطور بوده؟')['شواهد'][0]['review_id'],'38074516')
        self.assertFalse(answer(self.db,'3331597','دوام چطور بوده؟')['شواهد'])

    def test_comparison(self):
        r=compare(self.db,['252058','3331597']); self.assertIn('وجود ندارد',r['استنتاج'])
        stats=r['محصولات'][0]['آمار نظرها']
        self.assertEqual((stats['reviews'],stats['yes'],stats['votes']),(2,1,2))
        self.assertEqual(stats['رأی منفی'],1)
        self.assertEqual(stats['درصد رأی پیشنهاد خرید'],50.0)

    def test_manager(self):
        r=manager(self.db,'برس‌ها و تجهیزات آرایشی')
        coverage=r['پوشش']
        self.assertEqual((coverage['products'],coverage['reviews'],coverage['yes'],coverage['votes']),(3,3,3,3))
        self.assertEqual(coverage['negative_votes'],0)
        self.assertEqual(coverage['positive_vote_rate_pct'],100.0)
        self.assertEqual(len(r['برندها']),1)

    def test_undecided_vote_excluded(self):
        self.db.execute('SAVEPOINT variant')
        try:
            self.db.execute("UPDATE review SET status='no_idea' WHERE id='9897229'")
            s=manager(self.db,'کتاب صوتی')['پوشش']; self.assertEqual((s['reviews'],s['yes'],s['votes']),(2,0,1))
        finally:
            self.db.execute('ROLLBACK TO variant'); self.db.execute('RELEASE variant')

    def test_negative_vote_baseline_misses_complaint(self):
        ids={row[0] for row in self.db.execute("SELECT id FROM review WHERE pid='252058' AND status='not_recommended'")}
        self.assertNotIn('9897229',ids);self.assertEqual(manager(self.db,'کتاب صوتی')['شکایت‌ها در فیلد معایب'][0]['review_id'],'9897229')

if __name__=='__main__': unittest.main()
