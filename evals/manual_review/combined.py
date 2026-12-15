"""Separate, offline reporting for completed blinded reviews."""
import argparse
import json
from pathlib import Path

from evals.manual_review import FLAGS, ReviewError, agreement, load_labels
from evals.scoring.metrics import Rate


def summarize(labels, key, pending):
    ids = [k['sample_id'] for k in key]
    identities = [(k['run_id'], k['model'], k['item_id'], k['repetition']) for k in key]
    if not key or any(not all(i[:3]) for i in identities):
        raise ReviewError('combined key requires source run identities')
    if len(set(identities)) != len(identities) or len(set(ids)) != len(ids):
        raise ReviewError('duplicate source or sample identity')
    supplied = [lab.sample_id for lab in labels] + pending
    if len(set(supplied)) != len(supplied) or set(supplied) != set(ids):
        raise ReviewError('review rows do not match the sample key')

    def group(samples):
        selected = {k['sample_id'] for k in samples}
        reviewed = [lab for lab in labels if lab.sample_id in selected]
        result = agreement(reviewed, samples)
        n = len(reviewed)
        result.update(sampled=len(samples), pending=len(samples)-n,
                      coverage=Rate(n, len(samples)).to_json(),
                      faithful_rate=Rate(result['labels']['faithful'], n).to_json(),
                      agreement_rate=Rate(result['agree'], n).to_json(),
                      flags={f: sum(lab.flags[f] for lab in reviewed) for f in FLAGS},
                      reviewers=sorted({lab.reviewer for lab in reviewed}))
        result['note'] = 'No inter-rater agreement measured; intervals are descriptive, not population estimates.'
        return result

    return {'overall': group(key), 'by_model': {
        model: group([k for k in key if k['model'] == model])
        for model in sorted({k['model'] for k in key})}, 'by_run': {
        run: group([k for k in key if k['run_id'] == run])
        for run in sorted({k['run_id'] for k in key})}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    args = parser.parse_args(argv)
    try:
        labels, pending = load_labels(args.labels)
        key = json.loads((args.labels.parent / 'review-key.DO-NOT-OPEN-UNTIL-LABELLED.json').read_text(encoding='utf-8'))['samples']
        result = summarize(labels, key, pending)
        print(json.dumps(result, indent=2))
    except (ReviewError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'refused: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
