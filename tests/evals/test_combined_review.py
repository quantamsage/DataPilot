import pytest
from evals.manual_review import FLAGS, Label, ReviewError
from evals.manual_review.combined import summarize


def test_combined_coverage():
    key = [dict(sample_id=str(i), run_id=m, model=m, item_id=str(i), repetition=1, auto_flags=[])
           for i, m in enumerate(['a', 'a', 'b'])]
    labels = [Label('0', 'faithful', dict.fromkeys(FLAGS, False), 'J', '2026-12-15')]
    result = summarize(labels, key, ['1', '2'])
    assert result['overall']['pending'] == 2
    assert result['by_model']['a']['faithful_rate']['denominator'] == 1
    assert result['by_model']['b']['faithful_rate']['value'] is None
    assert result['by_run']['a']['coverage']['value'] == .5
    with pytest.raises(ReviewError):
        summarize(labels, key, ['1'])
    with pytest.raises(ReviewError):
        summarize(labels, key, ['0', '1', '2'])
    with pytest.raises(ReviewError):
        summarize(labels, key + [dict(key[0], sample_id='3')], ['1', '2', '3'])
