"""Tab-delimited PIT reader export (Scan Date/Scan Time/HEX Tag ID) import test."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pymast import parsers

HEADER = ('Scan Date\tScan Time\tDownload Date\tDownload Time\tS/N\tReader ID\t'
          'HEX Tag ID\tDEC Tag ID\t"Temperature,C"\t"Signal,mV"\tIs Duplicate\n')
ROWS = [
    '03/10/2026\t10:49:06.110\t10/21/2026\t15:09:38\t1695\t95\t3DD.003E53A1DE\t989.001045668318\t\t\t\n',
    '03/10/2026\t11:33:35.800\t10/21/2026\t15:09:38\t1695\t95\t3DD.003E53A1DE\t989.001045668318\t\t\tYes\n',
]


def test_pit_tsv_import(tmp_path):
    src = tmp_path / 'reader.txt'
    src.write_text(HEADER + ''.join(ROWS), encoding='utf-8')
    db = tmp_path / 'pit.h5'

    parsers.PIT(str(src), str(db), rec_id='1695', study_tags=[])

    raw = pd.read_hdf(db, key='raw_data')
    assert len(raw) == 2
    assert set(raw['rec_id']) == {'1695'}
    assert set(raw['freq_code']) == {'3DD.003E53A1DE'}
    assert raw['time_stamp'].iloc[0] == pd.Timestamp('2026-03-10 10:49:06.110')


def test_pit_multiple_compact_ladder_format(tmp_path):
    src = tmp_path / 'ladder.csv'
    src.write_text('site,HextTAG,detected,antenna\n'
                   'XTF,3DD.003E53B9FF,2026-10-20 23:53:53,4\n'
                   'XTF,3DD.003E53B9FF,2026-10-21 01:47:08,1\n', encoding='utf-8')
    db = tmp_path / 'ladder.h5'

    parsers.PIT_Multiple(str(src), str(db), ant_to_rec_dict={1: 'R0001', 4: 'R0004'})

    raw = pd.read_hdf(db, key='raw_data')
    assert sorted(raw['rec_id']) == ['R0001', 'R0004']
    assert set(raw['freq_code']) == {'3DD.003E53B9FF'}
