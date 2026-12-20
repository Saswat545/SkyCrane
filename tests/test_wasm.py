import subprocess
import unittest

class WasmTest(unittest.TestCase):
    def test_wasm_can_load_scene_and_step(self):
        result = subprocess.run(['node', 'wasm_smoke.mjs'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('MuJoCo WASM stepped', result.stdout)
