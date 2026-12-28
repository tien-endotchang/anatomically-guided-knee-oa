import unittest

from kneeoa.numerics.cohort import splits


class SplitTests(unittest.TestCase):
    def test_reject_opposite_knees_in_different_partitions(self):
        cv = dict(pool_ids=["a_L", "a_R"], test_ids=["b_L"],
                  folds=[dict(train=["a_L"], val=["a_R"]), dict(train=["a_R"], val=["a_L"])])
        with self.assertRaisesRegex(ValueError, "Participant"):
            list(splits(cv))

    def test_validation_exactly_once(self):
        cv = dict(pool_ids=["a_L", "b_R"], test_ids=["c_L"],
                  folds=[dict(train=["a_L"], val=["b_R"])]*2)
        with self.assertRaisesRegex(ValueError, "Validation"):
            list(splits(cv))
