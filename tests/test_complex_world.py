"""Training world isolation, reproducibility, and original-rule preservation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET


TOOL = Path(__file__).resolve().parents[1]/"tools"/"make_complex_world.py"
spec = importlib.util.spec_from_file_location("make_complex_world", TOOL)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)

# A self-contained original-like fixture avoids depending on the vendor checkout.
SOURCE = b'''<?xml version="1.0"?><sdf version="1.10"><world name="robomini">
<physics type="dart"><max_step_size>0.001</max_step_size></physics>
<plugin filename="librobomini_sim_system.so" name="robomini::sim::RobominiSim">
  <fire_rate>3.0</fire_rate><target_radius>0.35</target_radius>
  <rune_axis_blue>0 -0.116 0.928</rune_axis_blue><max_yaw_accel>300</max_yaw_accel>
</plugin><include><uri>model://energy_rune</uri><name>energy_rune</name></include>
<model name="launcher"><link name="pitch"/><joint name="pitch_joint" type="revolute">
<axis><xyz>1 0 0</xyz></axis></joint></model>
<light name="sun" type="directional"><diffuse>0.92 0.92 0.92 1</diffuse></light>
<light name="fill" type="directional"><diffuse>0.35 0.36 0.42 1</diffuse></light>
<scene><ambient>0.45 0.45 0.45 1</ambient><background>0.55 0.62 0.72 1</background></scene>
</world></sdf>'''


class ComplexWorldTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root/"original.sdf"
        self.source.write_bytes(SOURCE)

    def tearDown(self):
        self.temp.cleanup()

    def make(self, name="training.sdf", **kwargs):
        return generator.make_complex_world(self.source, self.root/name, **kwargs)

    def test_source_and_all_original_rules_models_joints_are_unchanged(self):
        result = self.make(seed=12, level="hard")
        self.assertEqual(self.source.read_bytes(), SOURCE)
        original = ET.fromstring(SOURCE).find("world")
        generated = ET.parse(result["world_path"]).getroot().find("world")
        self.assertEqual(generated.get("name"), "robomini")
        for tag in ("plugin", "include", "model", "joint", "physics"):
            before = original.findall(tag)
            after = generated.findall(tag)[:len(before)]
            self.assertEqual([ET.tostring(x) for x in before], [ET.tostring(x) for x in after])
        manifest = json.loads(result["manifest_path"].read_text())
        self.assertTrue(manifest["modified_for_training"])
        self.assertFalse(manifest["competition_acceptance_world"])
        self.assertEqual(manifest["source_world_sha256"], hashlib.sha256(SOURCE).hexdigest())
        added = [m for m in generated.findall("model") if m.get("name").startswith(generator.PREFIX)]
        self.assertTrue(4 <= len(added) <= 20)
        self.assertTrue(all(m.findtext("static") == "true" for m in added))
        self.assertTrue(all(not list(m.iter("collision")) for m in added))
        self.assertTrue(all(m.find("link/visual/geometry") is not None for m in added))

    def test_rejects_direct_symlink_and_hardlink_source_overwrite(self):
        with self.assertRaises(ValueError):
            generator.make_complex_world(self.source, self.source)
        symlink = self.root/"alias.sdf"
        symlink.symlink_to(self.source)
        with self.assertRaises(ValueError):
            generator.make_complex_world(self.source, symlink)
        hardlink = self.root/"hardlink.sdf"
        hardlink.hardlink_to(self.source)
        with self.assertRaises(ValueError):
            generator.make_complex_world(self.source, hardlink)
        self.assertEqual(self.source.read_bytes(), SOURCE)

    def test_seed_reproducibility_and_seed_diversity(self):
        first = self.make("one.sdf", seed=93)
        second = self.make("two.sdf", seed=93)
        third = self.make("three.sdf", seed=94)
        self.assertEqual(first["world_path"].read_bytes(), second["world_path"].read_bytes())
        self.assertEqual(first["manifest"], second["manifest"])
        self.assertNotEqual(first["world_path"].read_bytes(), third["world_path"].read_bytes())

    def test_sides_padding_and_bounded_lighting(self):
        for side, sign in (("blue", -1), ("red", 1)):
            result = self.make(side+".sdf", side=side, level="hard", seed=8)
            metadata = result["manifest"]
            board = next(x for x in metadata["objects"] if x["name"].endswith("backdrop"))
            self.assertAlmostEqual(board["position_m"][1], -sign*.45)
            rods = [x for x in metadata["objects"] if "occluder" in x["name"]]
            self.assertEqual(len(rods), 2)
            self.assertTrue(all(abs(x["position_m"][1]-sign*.35) < 1e-10 for x in rods))
            self.assertTrue(all(x["dimensions_m"][0] <= .025 for x in rods))
            self.assertTrue(all(.18 <= v <= .80 for v in metadata["ambient_rgb"]))
            self.assertTrue(all(.05 <= v <= 1 for x in metadata["lights"] for v in x["diffuse_rgba"][:3]))

    def test_directory_output_uses_training_filename_and_rejects_reprocessing(self):
        result = self.make("new_training", seed=51)
        self.assertEqual(result["world_path"].name, "training_world_51.sdf")
        self.assertTrue(result["manifest_path"].is_file())
        with self.assertRaises(ValueError):
            generator.make_complex_world(result["world_path"], self.root/"nested.sdf")

    def test_extreme_and_nightmare_have_dense_static_visuals_and_explicit_decoys(self):
        for level, count, decoys, rods, lights in [('extreme', 104, 4, 8, 3),
                                                  ('nightmare', 155, 7, 10, 5)]:
            result = self.make(level+'.sdf', level=level, seed=51)
            meta = result['manifest']
            world = ET.parse(result['world_path']).getroot().find('world')
            added = [m for m in world.findall('model') if m.get('name').startswith(generator.PREFIX)]
            actual = sum(len(list(m.iter('visual'))) for m in added)
            self.assertEqual(actual, count)
            self.assertEqual(meta['actual_added_visual_count'], actual)
            self.assertTrue(80 <= actual <= 180)
            self.assertLessEqual(len(added), 20)  # Dense primitives share one link.
            self.assertEqual(len(meta['decoy_plate_objects']), decoys)
            self.assertFalse(meta['dynamic_obstacles'])
            self.assertEqual(meta['added_light_count'], lights)
            self.assertTrue(all(m.findtext('static') == 'true' for m in added))
            self.assertTrue(all(not list(m.iter('collision')) for m in added))
            names = {v.get('name') for m in added for v in m.iter('visual')}
            for decoy in meta['decoy_plate_objects']:
                self.assertEqual(len(decoy['visual_names']), 5)
                self.assertTrue(set(decoy['visual_names']).issubset(names))
                self.assertFalse(decoy['actual_rune_target'])
                self.assertEqual(decoy['intended_training_label'], 'background_decoy')
            foreground = [x for x in meta['objects'] if 'occluder' in x['name']]
            self.assertEqual(len(foreground), rods)
            self.assertTrue(all(abs(x['position_m'][0])-x['dimensions_m'][0]/2 >= .20 for x in foreground))
            self.assertTrue(all(abs(x['position_m'][1]+.35) < 1e-9 for x in foreground))
            self.assertTrue(any('wall_' in x['name'] for x in meta['objects']))
            self.assertTrue(any('glare_patch_' in x['name'] for x in meta['objects']))
            original = ET.fromstring(SOURCE).find('world')
            for tag in ('plugin', 'include', 'model', 'joint', 'physics'):
                before = original.findall(tag)
                after = world.findall(tag)[:len(before)]
                self.assertEqual([ET.tostring(x) for x in before], [ET.tostring(x) for x in after])
            self.assertEqual(self.source.read_bytes(), SOURCE)

    def test_dense_seed_reproducibility_variation_and_red_foreground(self):
        a = self.make('dense_a.sdf', level='nightmare', side='red', seed=71)
        b = self.make('dense_b.sdf', level='nightmare', side='red', seed=71)
        c = self.make('dense_c.sdf', level='nightmare', side='red', seed=72)
        self.assertEqual(a['world_path'].read_bytes(), b['world_path'].read_bytes())
        self.assertEqual(a['manifest'], b['manifest'])
        self.assertNotEqual(a['world_path'].read_bytes(), c['world_path'].read_bytes())
        rods = [x for x in a['manifest']['objects'] if 'occluder' in x['name']]
        self.assertTrue(all(abs(x['position_m'][1]-.35) < 1e-9 for x in rods))
        self.assertTrue(all(.08 <= x <= .8 for x in a['manifest']['ambient_rgb']))


if __name__ == "__main__":
    unittest.main()
