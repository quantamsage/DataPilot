import json
from collections import Counter

import pytest

from evals.manual_review import ReviewError, draw_sample, load_labels, write_review_files


def pool():
    return [dict(run_id=f'run-{m}', model=m, item_id=str(i), category=str(i % 3),
                 status='answered', explanation='answer', classified={'exclusion': None},
                 result_rows=[[j] for j in range(20)]) for m in 'abc' for i in range(9)]


def test_balanced_reproducible_full_evidence():
    records = pool()
    questions = {str(i): 'question' for i in range(9)}
    rows, key = draw_sample(records, 15, 7, questions)
    assert (rows, key) == draw_sample(records[::-1], 15, 7, questions)
    assert Counter(k['model'] for k in key) == dict(a=5, b=5, c=5)
    assert all(k['run_id'] == f"run-{k['model']}" for k in key)
    assert all(len(json.loads(r['result_preview'])['rows']) == 20 for r in rows)
    assert all('run_id' not in r and 'model' not in r for r in rows)


def test_shortfall_and_duplicate_refused():
    records = pool()
    questions = {str(i): 'question' for i in range(9)}
    with pytest.raises(ReviewError, match='insufficient'):
        draw_sample(records, 30, 7, questions)
    with pytest.raises(ReviewError, match='duplicate'):
        draw_sample(records + records[:1], 15, 7, questions)


def test_duplicate_csv_and_overwrite_refused(tmp_path):
    rows, key = draw_sample(pool(), 15, 7, {str(i): 'question' for i in range(9)})
    write_review_files(tmp_path, rows, key, 7)
    with pytest.raises(ReviewError, match='not replaced'):
        write_review_files(tmp_path, rows, key, 7)
    path = tmp_path / 'review.csv'
    with path.open('a', encoding='utf-8') as handle:
        handle.write(path.read_text(encoding='utf-8').splitlines()[1] + '\n')
    with pytest.raises(ReviewError, match='duplicate'):
        load_labels(path)
