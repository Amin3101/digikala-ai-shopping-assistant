import json

from src import model


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode('utf-8')


def test_generate_comparison_preserves_data_and_adds_model_report(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured['url'] = request.full_url
        captured['payload'] = json.loads(request.data.decode('utf-8'))
        return _Response({'choices': [{'message': {'content': 'مقایسه فارسی آزمایشی'}}], 'usage': {'total_tokens': 12}})

    monkeypatch.setattr(model.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setenv('SHOP_MODEL', 'qwen2.5:3b')
    monkeypatch.setenv('SHOP_BASE', 'http://localhost:11434/v1')
    original = {'محصولات': [{'id': '1'}, {'id': '2'}], 'مقایسه معیارها': []}

    result = model.generate_comparison(original)

    assert result['محصولات'] == original['محصولات']
    assert result['گزارش تولیدشده'] == 'مقایسه فارسی آزمایشی'
    assert result['generation'] == 'model'
    assert captured['url'] == 'http://localhost:11434/v1/chat/completions'
    assert captured['payload']['model'] == 'qwen2.5:3b'
    fact_sheet = json.loads(captured['payload']['messages'][1]['content'].split('):\n', 1)[1])
    assert fact_sheet['products'][0]['catalog_rating_scale'] == 'از ۱۰۰'
    assert fact_sheet['products'][0]['recorded_advantages'] == []
    assert 'در داده‌های بازیابی‌شده' in captured['payload']['messages'][0]['content']
    assert captured['payload']['temperature'] == 0.1


def test_generate_manager_report_preserves_statistics(monkeypatch):
    monkeypatch.setattr(
        model.urllib.request,
        'urlopen',
        lambda request, timeout: _Response({'choices': [{'message': {'content': 'گزارش مدیریتی آزمایشی'}}]}),
    )
    original = {'دسته': 'آرایشی', 'پوشش': {'products': 10, 'reviews': 25}}

    captured = {}

    def fake_urlopen(request, timeout):
        captured['payload'] = json.loads(request.data.decode('utf-8'))
        return _Response({'choices': [{'message': {'content': 'گزارش مدیریتی آزمایشی'}}]})

    monkeypatch.setattr(model.urllib.request, 'urlopen', fake_urlopen)
    result = model.generate_manager_report(original)

    assert result['پوشش'] == original['پوشش']
    assert result['گزارش تولیدشده'] == 'گزارش مدیریتی آزمایشی'
    assert 'review_record_count تعداد رکوردهای نظر است، نه تعداد افراد یکتا' in captured['payload']['messages'][0]['content']
    context = json.loads(captured['payload']['messages'][1]['content'].split('):\n', 1)[1])
    assert context['coverage']['review_record_count'] == 25


def test_manager_context_deduplicates_products_and_preserves_vote_denominators():
    result = {
        'دسته': 'آرایشی',
        'پوشش': {'products': 2, 'reviews': 40, 'yes': 12, 'votes': 30,
                 'negative_votes': 18, 'positive_vote_rate_pct': 40.0},
        'شکایت‌ها در فیلد معایب': [],
        'برندها': [],
        'محصولات پرنظر با کمتر از نصف آرای موافق': [
            {'id': 'p1', 'title_display': 'محصول اول', 'reviews': 20,
             'yes': 4, 'votes': 10, 'negative_votes': 6, 'positive_vote_rate_pct': 40.0},
            {'id': 'p1', 'title_display': 'محصول اول', 'reviews': 20,
             'yes': 4, 'votes': 10, 'negative_votes': 6, 'positive_vote_rate_pct': 40.0},
        ],
    }
    context = model._manager_report_context(result)
    assert len(context['products_below_50_percent_positive_votes']) == 1
    assert context['products_below_50_percent_positive_votes'][0]['explicit_votes'] == 10
    assert context['coverage']['positive_vote_rate_pct'] == 40.0
