from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tune import candidates, local_cores, quota, thread_limit


class CpuTests(TestCase):
    @patch("tune.os.sched_getaffinity", return_value=set(range(96)))
    @patch("tune.quota", return_value=4)
    def test_four_cpu_limit(self, quota_mock, affinity_mock):
        self.assertEqual(thread_limit(96), 4)
        self.assertEqual(thread_limit(2), 2)
        affinity_mock.return_value = {3, 7}
        self.assertEqual(thread_limit(4), 2)

    def test_quota(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpu.max").write_text("max 100000")
            self.assertIsNone(quota(root))
            (root / "cpu.max").write_text("250000 100000")
            self.assertEqual(quota(root), 2)
            (root / "cpu.max").write_text("50000 100000")
            self.assertEqual(quota(root), 1)

    def test_select_only_allowed_cpus_on_one_node(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu, node, siblings in [
                (1, 0, "0,1"),
                (3, 1, "2,3"),
                (2, 1, "2,3"),
                (8, 1, "8,9"),
            ]:
                folder = root / f"cpu{cpu}"
                (folder / f"node{node}").mkdir(parents=True)
                (folder / "topology").mkdir()
                (folder / "topology/thread_siblings_list").write_text(siblings)
            self.assertEqual(local_cores({1, 2, 3, 8}, root), [2, 8])
            self.assertEqual(local_cores({1, 3, 8}, root), [3, 8])
            self.assertEqual(local_cores({99}, root), [])

    def test_keep_odd_limit_and_skip_unavailable_pinning(self):
        self.assertEqual(
            list(candidates(3, [2, 4])), [(1, ""), (2, ""), (2, "2,4"), (3, "")]
        )
        self.assertEqual(list(candidates(2, [])), [(1, ""), (2, "")])
