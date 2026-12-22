"""`lutens dashboard` starts the dashboard. The dashboard itself is tested in dashboard/tests."""
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from helpers import ROOT
from lutens import cli


class Dashboard(unittest.TestCase):
    def test_passes_options_on_without_touching_devices_or_threads(self):
        with mock.patch.object(sys, 'path', [*sys.path, str(ROOT)]), mock.patch('dashboard.server.app.main') as start, \
                mock.patch.object(cli, 'setup') as setup:
            cli.main(['dashboard', '--port', '9000', '--no-open'])
        start.assert_called_once_with(['--port', '9000', '--no-open'], prog='lutens dashboard')
        setup.assert_not_called()

    def test_works_from_any_folder(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, '-m', 'lutens.cli', 'dashboard', '--help'], cwd=d, text=True, capture_output=True,
                               env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')))
        self.assertEqual(p.returncode, 0, p.stderr)
        for word in ('usage: lutens dashboard', '--runs', '--port', '--no-open'):
            self.assertIn(word, p.stdout)


if __name__ == '__main__':
    unittest.main()
