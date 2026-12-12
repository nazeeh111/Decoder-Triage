"""Cached sources must match their digests before any download or replacement."""

import unittest
from pathlib import Path
from unittest.mock import patch

from triage.inputs import fetch, verify


class Integrity(unittest.TestCase):
    def test_corrupted_cache_does_not_trigger_replacement(self):
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "read_bytes", return_value=b"incorrect") as reader,
            patch.object(Path, "write_bytes") as writer,
            patch("triage.inputs.urlopen") as request,
        ):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                fetch(Path("work/fake-cache"))
            reader.assert_called_once()
            writer.assert_not_called()
            request.assert_not_called()

    def test_empty_observables(self):
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify(b"", "r30", "obs_flips_actual.b8")
