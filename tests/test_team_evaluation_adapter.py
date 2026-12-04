"""Prevent silently evaluating a different population or corrupted scores."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/models/multidata'))
from evaluate_team import population_status, read_scores


class TeamEvaluationTests(unittest.TestCase):
    def test_only_registered_matching_digest_is_accepted(self):
        manifest = pd.DataFrame([dict(dataset='toy', digest='abc', n_accounts=2)])
        self.assertEqual(population_status('toy', {'digest': 'abc'}, manifest)['status'], 'verified')
        self.assertEqual(population_status('toy', {'digest': 'changed'}, manifest)['status'], 'population_digest_mismatch')
        self.assertEqual(population_status('other', {'digest': 'abc'}, manifest)['status'], 'awaiting_team_manifest')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            population_status('toy', {'digest': 'abc'}, pd.concat([manifest, manifest]))

    def test_score_hash_and_string_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            content = b'user_id,account_is_fake\n001,0\n010,1\n'
            (root / 'scores.csv').write_bytes(content)
            (root / 'scores_manifest.json').write_text(json.dumps({'scores_sha256': hashlib.sha256(content).hexdigest()}))
            scores, _ = read_scores(root)
            self.assertEqual(scores.user_id.tolist(), ['001', '010'])
            (root / 'scores.csv').write_bytes(content + b'\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                read_scores(root)

    def test_duplicate_or_empty_account_ids_fail(self):
        for content in [b'user_id\n001\n001\n', b'user_id,score\n,1\n001,2\n']:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / 'scores.csv').write_bytes(content)
                (root / 'scores_manifest.json').write_text(json.dumps({'scores_sha256': hashlib.sha256(content).hexdigest()}))
                with self.assertRaisesRegex(ValueError, 'unique'):
                    read_scores(root)


if __name__ == '__main__':
    unittest.main()
