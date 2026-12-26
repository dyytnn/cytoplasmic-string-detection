"""Synthetic tests: no study data or patient identifiers needed."""

import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from run_jmlmc_patient_overlap import original_patients


def test_historical_membership_does_not_use_revised_assignment(tmp_path):
    fixture = tmp_path / 'frames.csv'
    with fixture.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source', 'patient', 'image', 'split'])
        writer.writerows([
            ['data_622_2/train/a', 'a', 'train0.png', 'val'],
            ['data_622_2/test/a', 'a', 'test0.png', 'train'],
            ['data_622_2/test/b', 'b', 'test1.png', 'test'],
            ['data_622_2/val/b', 'b', 'val0.png', 'test'],
            ['negative_review/train_neg/extra', 'b', 'neg.png', 'test'],
        ])
    patients, frames = original_patients(fixture)
    assert patients['train'] & patients['test'] == {'a'}
    assert patients['test'] - patients['train'] == {'b'}
    assert set(frames) == {'test0', 'test1'}
