import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import engine
import main
import numpy as np
import upstream


class DownloadTests(unittest.TestCase):
    def test_hash_and_reuse(self):
        payload = b"verified"
        manifest = {"test.py": hashlib.sha256(payload).hexdigest()}
        with (
            tempfile.TemporaryDirectory() as data,
            patch.object(upstream, "DIGESTS", manifest),
        ):
            with patch.object(
                upstream, "urlopen", return_value=io.BytesIO(payload)
            ) as mock:
                path = upstream.prepare(Path(data)) / "test.py"
                self.assertEqual(path.read_bytes(), payload)
                upstream.prepare(Path(data))
                mock.assert_called_once()
            path.write_bytes(b"corrupt")
            with (
                patch.object(upstream, "urlopen", return_value=io.BytesIO(b"wrong")),
                self.assertRaisesRegex(ValueError, "SHA-256"),
            ):
                upstream.prepare(Path(data))
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_bytes(), b"corrupt")


class EngineTests(unittest.TestCase):
    def test_history_window(self):
        history = [(str(i), "да") for i in range(5)]
        text = engine.prompt(history, "тест")
        self.assertNotIn("0", text)
        self.assertTrue(text.startswith("Человек: 1\nКашка: да\n"))
        self.assertTrue(text.endswith("Человек: тест\nКашка:"))

    def test_repetition_and_blocked_continuations(self):
        logits = np.zeros(100, dtype=np.float32)
        logits[:6] = [10, 9.5, 12, 9, 15, -4]
        ids, p = engine.distribution(logits, [0, 0, 5], [[2], [5, 4], [7, 3]])
        self.assertNotIn(2, ids)
        self.assertNotIn(4, ids)
        self.assertIn(3, ids)
        self.assertEqual(ids[p.argmax()], 1)
        self.assertAlmostEqual(logits[5], -4 * 1.12 / 0.85, places=5)
        self.assertAlmostEqual(sum(p), 1)

    def test_sampling_thresholds(self):
        ids, p = engine.distribution(np.arange(100, dtype=np.float32), [0], [])
        self.assertEqual(ids.tolist(), [97, 98, 99])
        self.assertAlmostEqual(sum(p), 1)

    def test_invalid_channels(self):
        with (
            patch.dict(
                os.environ, {"DISCORD_TOKEN": "test", "KASHKA_CHANNELS": "1,wrong"}
            ),
            self.assertRaisesRegex(SystemExit, "KASHKA_CHANNELS"),
        ):
            main.settings()

    def test_channel_list(self):
        with patch.dict(
            os.environ,
            {
                "DISCORD_TOKEN": "test",
                "KASHKA_CHANNELS": "1234567890123456, 2345678901234567",
            },
        ):
            self.assertEqual(main.settings()[1], {1234567890123456, 2345678901234567})
