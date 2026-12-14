from decimal import Decimal

import pytest

from evals.gold import GoldAnswer
from evals.scoring import compare as comparator
from evals.scoring.explanation import check_explanation
from evals.scoring.metrics import model_metrics


@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf'), Decimal('sNaN')])
@pytest.mark.parametrize('places', [None, 2])
def test_nonfinite_mismatch(value, places):
    assert not comparator.numbers_match(Decimal('1.25'), value, places)


def test_assignment_limit(monkeypatch):
    monkeypatch.setattr(comparator, 'MAX_COLUMN_ASSIGNMENTS', 0)
    gold = GoldAnswer(columns=['a'], rows=[[1]])
    result = comparator.compare(gold, ['a'], [[1]])
    assert not result.match and result.evaluator_limit


def test_explanation_nonfinite():
    result = check_explanation('Total 5', question='', result_rows=[[float('nan'), 5]],
                               row_count=1, truncated=False, data_text='')
    assert not result.flags


def test_cost_separation():
    row = dict(status='answered', answerable=True, classified=dict(outcome='correct', exclusion=None, attempt_kinds=[]),
               charged_usd='0.30', calls=[dict(estimated_cost_usd='0.10'), {}])
    cost = model_metrics([row])['cost_usd']
    assert cost['total'] == '0.30'
    assert cost['reported_usage_estimate_total'] == '0.10'
    assert cost['calls_with_usage_estimate'] == 1
    assert cost['calls_total'] == 2
