import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from edgecvbench.config import expand_benchmark_matrix, load_config
from edgecvbench.engine_builder import (
    EngineBuildError,
    build_engine,
    parse_shape_spec,
    plan_config_engines,
)

ROOT = Path(__file__).resolve().parents[1]


class _Input:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


def make_fake_trt(inputs, parse_ok=True, plan=b"PLAN"):
    """A fake `tensorrt` module that records what the builder was asked to do."""
    calls = SimpleNamespace(flags=[], pool=None, profiles=[], calibration_profile=None, parsed=None)

    class ILogger:
        pass

    class Config:
        int8_calibrator = None

        def set_memory_pool_limit(self, kind, size):
            calls.pool = (kind, size)

        def set_flag(self, flag):
            calls.flags.append(flag)

        def add_optimization_profile(self, profile):
            calls.profiles.append(profile.shapes)

        def set_calibration_profile(self, profile):
            calls.calibration_profile = profile

    class Profile:
        def __init__(self):
            self.shapes = {}

        def set_shape(self, name, low, opt, high):
            self.shapes[name] = (low, opt, high)

    class Network:
        num_inputs = len(inputs)

        def get_input(self, index):
            return inputs[index]

    class Builder:
        def __init__(self, logger):
            self.logger = logger

        def create_network(self, flags):
            return Network()

        def create_builder_config(self):
            calls.config = Config()
            return calls.config

        def create_optimization_profile(self):
            return Profile()

        def build_serialized_network(self, network, config):
            return plan

    class OnnxParser:
        num_errors = 0 if parse_ok else 2

        def __init__(self, network, logger):
            self.logger = logger

        def parse_from_file(self, path):
            calls.parsed = path
            if not parse_ok:
                self.logger.log("ERROR", "unsupported op: NonZero")
            return parse_ok

        def get_error(self, index):
            return f"parser error {index}: Unsupported node Foo"

    trt = SimpleNamespace(
        ILogger=ILogger,
        IInt8EntropyCalibrator2=object,
        Builder=Builder,
        OnnxParser=OnnxParser,
        NetworkDefinitionCreationFlag=SimpleNamespace(),
        MemoryPoolType=SimpleNamespace(WORKSPACE="WORKSPACE"),
        BuilderFlag=SimpleNamespace(FP16="FP16", INT8="INT8"),
    )
    return trt, calls


class BuildEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.onnx = self.tmp / "m.onnx"
        self.onnx.write_bytes(b"onnx")
        self.out = self.tmp / "sub" / "m-fp16.engine"

    def test_fp16_static_writes_plan_with_flags_and_workspace(self):
        trt, calls = make_fake_trt([_Input("x", (1, 3, 8, 8))])
        build_engine(self.onnx, self.out, precision="fp16", workspace_gb=2, trt=trt, log=lambda *_: None)
        self.assertEqual(self.out.read_bytes(), b"PLAN")
        self.assertEqual(calls.flags, ["FP16"])
        self.assertEqual(calls.pool, ("WORKSPACE", 2 * 2**30))
        self.assertEqual(calls.parsed, str(self.onnx))
        self.assertEqual(calls.profiles, [])

    def test_fp32_sets_no_precision_flag(self):
        trt, calls = make_fake_trt([_Input("x", (1, 3))])
        build_engine(self.onnx, self.out, precision="fp32", trt=trt, log=lambda *_: None)
        self.assertEqual(calls.flags, [])

    def test_dynamic_input_gets_optimisation_profile(self):
        trt, calls = make_fake_trt([_Input("num", (1, -1, 2)), _Input("fixed", (1, 4))])
        build_engine(
            self.onnx, self.out, trt=trt, log=lambda *_: None, shapes=["num=1x1x2,1x2x2,1x4x2"]
        )
        self.assertEqual(calls.profiles, [{"num": ((1, 1, 2), (1, 2, 2), (1, 4, 2))}])

    def test_dynamic_input_without_profile_fails_clearly(self):
        trt, _ = make_fake_trt([_Input("num", (1, -1, 2))])
        with self.assertRaisesRegex(EngineBuildError, "num.*--shape"):
            build_engine(self.onnx, self.out, trt=trt, log=lambda *_: None)

    def test_unknown_shape_name_fails(self):
        trt, _ = make_fake_trt([_Input("x", (1, 3))])
        with self.assertRaisesRegex(EngineBuildError, "unknown input"):
            build_engine(self.onnx, self.out, trt=trt, log=lambda *_: None, shapes=["y=1,1,1"])

    def test_parse_errors_are_reported_verbatim(self):
        trt, _ = make_fake_trt([], parse_ok=False)
        with self.assertRaises(EngineBuildError) as ctx:
            build_engine(self.onnx, self.out, trt=trt, log=lambda *_: None)
        self.assertIn("parser error 1: Unsupported node Foo", str(ctx.exception))

    def test_failed_build_includes_builder_messages(self):
        trt, _ = make_fake_trt([_Input("x", (1,))], plan=None)
        with self.assertRaisesRegex(EngineBuildError, "failed to build"):
            build_engine(self.onnx, self.out, trt=trt, log=lambda *_: None)
        self.assertFalse(self.out.exists())

    def test_int8_without_calibration_data_fails_before_touching_tensorrt(self):
        with self.assertRaisesRegex(EngineBuildError, "calibration"):
            build_engine(self.onnx, self.out, precision="int8", trt=object())

    def test_missing_onnx_fails(self):
        with self.assertRaisesRegex(EngineBuildError, "does not exist"):
            build_engine(self.tmp / "nope.onnx", self.out, trt=object())


class ShapeSpecTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_shape_spec("a=1x2,3x4,5x6"), ("a", (1, 2), (3, 4), (5, 6)))

    def test_bad_specs(self):
        for bad in ("a", "a=1x2,3x4", "a=1x2,3x4x5,6x7", "=1,1,1", "a=ax1,1,1"):
            with self.assertRaises(EngineBuildError, msg=bad):
                parse_shape_spec(bad)


class ConfigPlanTests(unittest.TestCase):
    def jobs(self, config_name, models):
        config = load_config(ROOT / "configs" / config_name)
        return plan_config_engines(config, "M", models)

    def names(self, jobs):
        return {(j["model"], j["stage"]): (j["onnx"].name, j["output"].name) for j in jobs}

    def test_sam_engines_match_adapter_names_and_have_profiles(self):
        jobs = self.jobs("segmentation_v1.yaml", ["mobilesam", "efficientvit-sam-l0"])
        names = self.names(jobs)
        for model in ("mobilesam", "efficientvit-sam-l0"):
            self.assertEqual(names[(model, "encoder")], ("encoder.onnx", "encoder-fp16.engine"))
            self.assertEqual(names[(model, "decoder")], ("decoder.onnx", "decoder-fp16.engine"))
        decoder = next(j for j in jobs if j["model"] == "mobilesam" and j["stage"] == "decoder")
        self.assertIn("point_coords=1x1x2,1x2x2,1x4x2", decoder["shapes"])

    def test_depth_and_gdino_engine_names(self):
        depth = self.jobs("depth_v1.yaml", ["depth-anything-v2-small"])
        self.assertEqual(self.names(depth), {("depth-anything-v2-small", "model"): ("model.onnx", "depth-anything-v2-small-fp16.engine")})
        gdino = self.jobs("open_vocab_v1.yaml", ["grounding-dino-tiny"])
        self.assertEqual(
            self.names(gdino),
            {("grounding-dino-tiny", "model"): ("grounding_dino_tiny_800.onnx", "grounding-dino-tiny-fp16.engine")},
        )

    def test_model_without_declared_export_fails(self):
        with self.assertRaisesRegex(EngineBuildError, "does not declare"):
            plan_config_engines(load_config(ROOT / "configs/open_vocab_v1.yaml"), "M", ["yolov8n"], "int8")

    def test_declared_tensorrt_rows_are_planned_not_skipped(self):
        def status(config_name, model, runtime):
            rows = expand_benchmark_matrix(load_config(ROOT / "configs" / config_name))
            return {r["status"] for r in rows if r["model"] == model and r["runtime"] == runtime}

        self.assertEqual(status("segmentation_v1.yaml", "efficientvit-sam-l0", "tensorrt_fp16"), {"planned"})
        self.assertEqual(status("segmentation_v1.yaml", "mobilesam", "tensorrt_fp16"), {"planned"})
        self.assertEqual(status("depth_v1.yaml", "depth-anything-v2-small", "tensorrt_fp16"), {"planned"})
        self.assertEqual(status("open_vocab_v1.yaml", "grounding-dino-tiny", "tensorrt_fp16"), {"planned"})
        self.assertEqual(status("open_vocab_v1.yaml", "grounding-dino-tiny", "tensorrt"), {"skipped"})


if __name__ == "__main__":
    unittest.main()
