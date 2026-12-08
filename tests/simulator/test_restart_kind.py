import os
import tempfile
import unittest

import pyphare.pharein as ph
from pyphare.pharein import restarts


def make_nodes(folder, *sizes):
    for size in sizes:
        os.makedirs(f"{folder}/restore.000000/nodes.{size:07d}")


class RestartKindTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()
        ph.global_vars.sim = None

    def test_same_ranks_same_levels_is_native(self):
        make_nodes(self.folder, 4)
        self.assertEqual(restarts.restart_kind(self.folder, 4, 2, 2), "native")

    def test_other_ranks_is_any_rank_count(self):
        make_nodes(self.folder, 4)
        self.assertEqual(restarts.restart_kind(self.folder, 3, 2, 2), "any_rank_count")

    def test_more_levels_is_any_rank_count(self):
        make_nodes(self.folder, 4)
        self.assertEqual(restarts.restart_kind(self.folder, 4, 3, 2), "any_rank_count")

    def test_forced_is_any_rank_count(self):
        make_nodes(self.folder, 4)
        self.assertEqual(
            restarts.restart_kind(self.folder, 4, 2, 2, force=True), "any_rank_count"
        )

    def test_fewer_levels_raises(self):
        make_nodes(self.folder, 4)
        with self.assertRaises(ValueError):
            restarts.restart_kind(self.folder, 4, 1, 2)

    def test_several_nodes_folders_one_matching_is_native(self):
        make_nodes(self.folder, 4, 2)
        self.assertEqual(restarts.restart_kind(self.folder, 2, 2, 2), "native")

    def test_several_nodes_folders_none_matching_is_any_rank_count(self):
        make_nodes(self.folder, 4, 2)
        self.assertEqual(restarts.restart_kind(self.folder, 3, 2, 2), "any_rank_count")

    def test_no_nodes_folder_raises(self):
        with self.assertRaisesRegex(ValueError, self.folder):
            restarts.restart_kind(self.folder, 4, 2, 2)

    def test_tagging_restart_on_odd_step_warns(self):
        with self.assertWarnsRegex(UserWarning, "odd step 3"):
            restarts.warn_regrid_parity("tagging", 2, 3)

    def test_no_warning_when_regrids_keep_their_steps(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            restarts.warn_regrid_parity("tagging", 2, 4)
            restarts.warn_regrid_parity("tagging", 1, 3)
            restarts.warn_regrid_parity("boxes", 2, 3)
            restarts.warn_regrid_parity("tagging", 2, -1)

    def test_init_options_is_unknown(self):
        ph.global_vars.sim = None
        with self.assertRaisesRegex(ValueError, "init_options"):
            ph.Simulation(
                time_step_nbr=1,
                time_step=0.001,
                cells=10,
                dl=0.3,
                init_options=dict(dir=self.folder, restart_time=0.0),
            )


if __name__ == "__main__":
    unittest.main()
