"""Exercise the Mario launcher and runner without datasets or a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class MarioLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, HOME=str(self.root), PATH=f"{self.root}:{os.environ['PATH']}")
        self.env.pop('CUDA_VISIBLE_DEVICES', None)
        self.job = self.root/'runs/tiulpin2018_scheme_c_v2'
        for name in ['command_tiulpin2018.txt', 'scripts/methods/tiulpin2018/run.sh']:
            dest = self.root/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(Path(__file__).resolve().parents[1]/name, dest)
        for args in [('init', '-q'), ('add', '.'), ('-c', 'user.name=test', '-c',
                    'user.email=test@example.org', 'commit', '-qm', 'fixture')]:
            subprocess.run(['git', *args], cwd=self.root, env=self.env, check=True)
        gpu = self.root/'nvidia-smi'
        gpu.write_text('#!/bin/bash\n[[ "$2" == 1 ]] && echo GPU-mock\n')
        gpu.chmod(0o700)
        py = self.root/'isolated environment/bin/python'
        self.env.update(PY=str(py), KNEEOA_OAI_H5=str(self.root/'input X/oai.h5'),
                        KNEEOA_MOST_H5=str(self.root/'input Y/most.h5'),
                        OAI_ROOT=str(self.root/'input X'), MOST_ROOT=str(self.root/'input Y'))
        py.parent.mkdir(parents=True)
        py.write_text("""#!/bin/bash
set -eu
[[ "$1" != -V ]] || exit 0
[[ "$KNEEOA_MOST_H5" == "$HOME/input Y/most.h5" ]]
[[ "$KNEEOA_OAI_H5" == "$HOME/input X/oai.h5" ]]
[[ "$OAI_ROOT" == "$HOME/input X" && "$MOST_ROOT" == "$HOME/input Y" ]]
[[ "$KNEEOA_RUNS" == "$JOB/runs" ]]
[[ "$KNEEOA_REVISION" == "$(git rev-parse HEAD)" ]]
if [[ "$*" == *scheme_c* ]]; then action=train; else action="${!#}"; fi
echo "$CUDA_VISIBLE_DEVICES $action" >> "$JOB/actions"
if [[ "$action" == "${FAIL_AT:-}" ]]; then echo test-failure >&2; exit 17; fi
""")
        py.chmod(0o700)

    def launch(self, **env):
        return subprocess.run(['bash', '-e', 'command_tiulpin2018.txt'], cwd=self.root,
                              env={**self.env, **env}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)

    def test_first_error_and_retry(self):
        result = self.launch(FAIL_AT='oai')
        self.assertEqual(result.returncode, 17, result.stdout)
        self.assertEqual((self.job/'actions').read_text().splitlines(), ['GPU-mock preflight', 'GPU-mock oai'])
        result = self.launch(CUDA_VISIBLE_DEVICES='allocated')
        self.assertEqual(result.returncode, 0, result.stdout)
        log = (self.job/'execution.log').read_text()
        self.assertIn('test-failure', log)
        self.assertIn('Completed.', log)
        self.assertEqual((self.job/'actions').read_text().splitlines()[2:],
                         ['allocated '+s for s in 'preflight oai most gpu ready train scores'.split()])
        (self.job/'REVISION').write_text('old')
        self.assertIn('Different job revision', self.launch().stdout)
        self.assertEqual((self.job/'REVISION').read_text(), 'old')

    def test_gpu_and_dirty_tree_guards(self):
        for value in ('', '0,1'):
            self.assertNotEqual(self.launch(CUDA_VISIBLE_DEVICES=value).returncode, 0)
        with (self.root/'command_tiulpin2018.txt').open('a') as f:
            f.write('# edited\n')
        self.assertIn('Local changes found', self.launch().stdout)
        self.assertFalse((self.job/'actions').exists())
