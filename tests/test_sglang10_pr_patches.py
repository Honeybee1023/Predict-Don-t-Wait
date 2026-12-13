"""CPU-only checks on the SGLang 1.0.0 patch inputs and their executable results."""

import ast
import asyncio
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch


PATCH_DIR = Path(__file__).resolve().parents[1] / "docs/upstream_prs/v1_0_0"
PATCHES = (
    PATCH_DIR / "pr10_tokenizer_no_cuda_init.patch",
    PATCH_DIR / "pr13_eagle_decode_zero_growth.patch",
    PATCH_DIR / "pr14_fa3_draft_extend_replay_dedup.patch",
)
ENTRYPOINTS = (
    "sglang.srt.managers.tokenizer_manager",
    "sglang.srt.managers.detokenizer_manager",
    "sglang.srt.entrypoints.http_server",
)
# A visible-device branch with no devices actually visible. BaseException
# also catches optional imports that swallow Exception. Record swallowed calls.
IMPORT_PROBE = """
import importlib, os, sys
from pathlib import Path
import torch
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert not torch.cuda.is_initialized()
calls = []
class CudaTouched(BaseException):
    pass
def stop(*args, **kwargs):
    calls.append(True)
    raise CudaTouched("CUDA initialization reached")
torch.cuda.current_device = torch.cuda._lazy_init = stop
if hasattr(torch._C, "_cuda_init"):
    torch._C._cuda_init = stop
torch.cuda.is_available = lambda: True
import sglang
assert Path(sglang.__file__).resolve().parent == Path(sys.argv[2]).resolve()
importlib.import_module(sys.argv[1])
assert not calls and not torch.cuda.is_initialized()
"""


def install_startup_tripwire(role):
    import traceback

    import pynvml
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert not torch.cuda.is_initialized()
    touches = []

    class CudaTouched(BaseException):
        pass

    def stop(*args, **kwargs):
        touches.append("".join(traceback.format_stack()))
        raise CudaTouched("CUDA initialization reached")

    torch.cuda.current_device = torch.cuda._lazy_init = torch._C._cuda_init = stop
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 4
    # Only substitute host inventory. Keep all CUDA getters live in the candidate.
    torch.cuda._get_nvml_device_index = lambda ordinal: ordinal
    pynvml.nvmlInit = pynvml.nvmlShutdown = lambda: None
    pynvml.nvmlDeviceGetHandleByIndex = lambda ordinal: ordinal
    pynvml.nvmlDeviceGetName = lambda handle: "NVIDIA H200"
    pynvml.nvmlDeviceGetCudaComputeCapability = lambda handle: (9, 0)
    from cuda.bindings import driver

    driver.cuInit = lambda flags: (0,)
    driver.cuDeviceGet = lambda idx: (0, idx)
    driver.cuDeviceGetName = lambda size, handle: (0, b"NVIDIA H200")
    driver.cuDeviceComputeCapability = lambda handle: (0, 9, 0)
    driver.cuDeviceTotalMem = lambda handle: (0, 143771 * 1024**2)
    if role in ("multi", "worker"):
        # Simulate an ordinal that NVML cannot map, as with a MIG deployment.
        torch.cuda._get_nvml_device_index = Mock(
            side_effect=RuntimeError("no NVML ordinal")
        )
    if role == "stock":
        # Pass stock's earlier SAIL probe to test the resolution regression itself.
        torch.cuda.get_device_name = lambda device=None: "NVIDIA H200"

    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[0] == "nvidia-smi":
            assert cmd[1:] == [
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ]
            output = "" if role in ("multi", "worker") else "143771\n" * 4
            return subprocess.CompletedProcess(cmd, 0, output, "")
        return real_run(cmd, *args, **kwargs)

    subprocess.run = run
    return touches


def startup_probe(role, package):
    import pickle
    from contextlib import ExitStack

    touches = install_startup_tripwire(role)
    import sglang

    assert Path(sglang.__file__).resolve().parent == Path(package)
    if role in ("worker", "detokenizer"):
        # Unpickling itself can import SGLang modules in a freshly spawned process.
        payload = sys.stdin.buffer.read()
        if role == "worker":
            from sglang.srt.entrypoints import http_server

            def read_args(_name):
                ports, args, info = pickle.loads(payload)
                assert args._resolution_finished
                return ports, args, info

            with (
                patch.object(http_server, "read_from_shared_memory", read_args),
            ):
                asyncio.run(check_lifespan(http_server))
        else:
            from sglang.srt.managers import detokenizer_manager as detok

            args, ports = pickle.loads(payload)
            assert args._resolution_finished
            loop = Mock()
            with (
                patch.object(detok.DetokenizerManager, "event_loop", loop),
                patch.object(
                    detok.DetokenizerManager, "multi_http_worker_event_loop", loop
                ),
                patch.object(detok.psutil, "Process", return_value=Mock()),
            ):
                detok.run_detokenizer_process(args, ports)
            loop.assert_called_once()
    else:
        from sglang import launch_server

        launch_server.load_plugins()
        args = launch_server.prepare_server_args(
            [
                "--model-path",
                os.environ["SGLANG10_MODEL"],
                "--tp-size",
                "4",
                "--attention-backend",
                "fa3",
                "--page-size",
                "64",
                "--mamba-ssm-dtype",
                "float32",
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-num-steps",
                "3",
                "--speculative-num-draft-tokens",
                "4",
                "--speculative-eagle-topk",
                "1",
                "--enable-linear-replayssm-spec",
                "--tokenizer-worker-num",
                "4" if role == "multi" else "1",
            ]
        )
        assert not getattr(args, "_resolution_finished", False)
        print("parsed", flush=True)
        if role == "inject":
            from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
            import torch

            @register_resolution_hook("handle_other_validations")
            def regression(record, previous):
                previous(record)
                # Optional integrations sometimes catch even BaseException.
                try:
                    torch.cuda.current_device()
                except BaseException:
                    pass

        # The CLI resolves in the parent before importing the HTTP engine.
        args.resolve_once()
        if role not in ("stock", "inject"):
            from sglang.srt.entrypoints import http_server
            from sglang.srt.entrypoints import engine

            info = {"max_req_input_len": 8192}
            procs = Mock(return_value=Mock(pid=123))
            supervisor_called = []
            detok_payload = []

            def capture_process(*args, **kwargs):
                target = kwargs.get("target")
                if target is http_server.run_detokenizer_process:
                    detok_payload.append(pickle.dumps(kwargs["args"]))
                return procs(*args, **kwargs)

            def run_worker(*args, **kwargs):
                # Take the actual supervisor handoff (including its pickle).
                # Give the bytes to a fresh interpreter with the trap installed.
                from multiprocessing.shared_memory import SharedMemory

                shm = SharedMemory(name=f"multi_tokenizer_args_{os.getpid()}")
                try:
                    run_child_probe("worker", package, bytes(shm.buf))
                finally:
                    shm.close()
                supervisor_called.append(True)

            def run_single(*args, **kwargs):
                asyncio.run(check_lifespan(http_server))
                supervisor_called.append(True)

            with ExitStack() as stack:
                for owner, name, substitute in (
                    (engine.mp, "Process", capture_process),
                    (
                        engine,
                        "_wait_for_scheduler_ready",
                        lambda *a: [info.copy() for _ in range(4)],
                    ),
                    (engine.SubprocessWatchdog, "start", lambda self: None),
                    (http_server, "_reserve_http_socket", lambda *a: None),
                    (http_server.uvicorn.Server, "run", run_single),
                    (http_server, "_run_uvicorn_workers", run_worker),
                ):
                    stack.enter_context(patch.object(owner, name, substitute))
                launch_server.run_server(args)
            assert (
                args._resolution_finished and args._model_config.quantization == "fp8"
            )
            assert supervisor_called == [True]
            assert procs.call_count == 5 and len(detok_payload) == 1
            run_child_probe("detokenizer", package, detok_payload[0])

    if touches:
        raise AssertionError("Frontend swallowed CUDA initialization\n" + touches[0])
    import torch

    assert not torch.cuda.is_initialized()
    for worker_only in (
        "sgl_kernel",
        "flashinfer.jit.core",
        "sglang.srt.managers.scheduler",
        "sglang.kernels.ops.attention.fla.utils",
    ):
        assert worker_only not in sys.modules, f"frontend imported {worker_only}"
    print(f"ready {role}", flush=True)


async def check_lifespan(http):
    from sglang.srt.managers.io_struct import GenerateReqInput

    def inventory(url, **kwargs):
        assert url.endswith("/model_info")
        return Mock(status_code=200, json=lambda: asyncio.run(http.model_info()))

    # Let the real warmup thread build the request and reach readiness. Only
    # the network and model response are simulated. Process its exact payload
    # below through the same chat adapter and tokenizer in this worker.
    send = Mock(return_value=Mock(status_code=200))
    with (
        patch.object(http.requests, "get", inventory),
        patch.object(http.requests, "post", send),
        patch.object(
            http, "kill_process_tree", side_effect=AssertionError("warmup failed")
        ),
    ):
        async with http.lifespan(http.app):
            manager = http.get_global_state().tokenizer_manager
            assert manager.mm_processor.__class__.__name__ == "QwenVLImageProcessor"
            request = GenerateReqInput(
                text="hello", sampling_params={"max_new_tokens": 1}
            )
            request.normalize_batch_and_arguments()
            manager._init_req_state(request)
            tokenized = await manager._tokenize_one_request(request)
            assert list(tokenized.input_ids) == manager.tokenizer.encode("hello")
        image, freeze = send.call_args_list
        assert image.args[0].endswith("/v1/chat/completions")
        assert freeze.args[0].endswith("/freeze_gc")
        payload = http.ChatCompletionRequest(**image.kwargs["json"])
        request, _ = http.app.state.openai_serving_chat._convert_to_internal_request(
            payload
        )
        request.normalize_batch_and_arguments()
        manager._init_req_state(request)
        tokenized = await manager._tokenize_one_request(request)
        features = tokenized.mm_inputs.mm_items
        assert features and all(item.feature.device.type == "cpu" for item in features)
        import pickle
        import torch

        expected = [item.feature.clone() for item in features]
        with patch.object(manager, "_dispatch_to_scheduler") as send_to_scheduler:
            await manager._send_one_request(tokenized)
        send_to_scheduler.assert_called_once()
        received = pickle.loads(pickle.dumps(send_to_scheduler.call_args.args[0]))
        received.unwrap_pickle_fields()
        from sglang.srt.managers.mm_utils import unwrap_shm_features

        restored = unwrap_shm_features(received).mm_inputs.mm_items
        assert len(restored) == len(expected)
        assert all(
            torch.equal(item.feature, original)
            for item, original in zip(restored, expected)
        )
        assert tokenized.input_ids
        assert (
            manager.mm_processor._fast_image_processor_device(manager.processor)
            == "cuda:0"
        )


def run_child_probe(role, package, payload):
    command = [sys.executable, "-B", __file__, "--startup-probe", role, package]
    result = subprocess.run(command, input=payload, capture_output=True, timeout=120)
    if result.returncode or f"ready {role}".encode() not in result.stdout:
        raise AssertionError(result.stderr.decode() + result.stdout.decode())


def patch_paths(patch):
    headers = re.findall(r"^--- a/(\S+)\n\+\+\+ b/(\S+)$", patch.read_text(), re.M)
    if not headers or any(
        old != new
        or not re.fullmatch(r"(?:(?:srt|kernels)/(?:\w+/)*\w+|_lazy_import)\.py", old)
        for old, new in headers
    ):
        raise ValueError(f"Unexpected patch paths in {patch.name}")
    return [old for old, _ in headers]


class PatchHygiene(unittest.TestCase):
    def test_patches_have_disjoint_package_relative_targets(self):
        self.assertEqual(set(PATCH_DIR.glob("*.patch")), set(PATCHES))
        seen = set()
        for patch in PATCHES:
            paths = patch_paths(patch)
            self.assertEqual(len(paths), len(set(paths)))
            self.assertTrue(seen.isdisjoint(paths))
            seen.update(paths)
        self.assertEqual(
            set(patch_paths(PATCHES[2])),
            {
                "srt/layers/attention/flashattention_backend.py",
                "srt/speculative/eagle_draft_extend_cuda_graph_runner.py",
            },
        )


def upstream_function(root, path, name, namespace, owner=None):
    """Run the patched production body without importing CUDA/Triton modules."""
    tree = ast.parse((root / path).read_text(), filename=path)
    if owner:
        tree = next(node for node in tree.body if getattr(node, "name", "") == owner)
    func = next(node for node in tree.body if getattr(node, "name", "") == name)
    code = "from __future__ import annotations\n" + ast.unparse(func)
    exec(compile(code, path, "exec"), namespace)
    return namespace[name]


class ReleasePatches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.getenv("SGLANG10_SOURCE")
        if configured:
            base = Path(configured).resolve()
        else:
            spec = importlib.util.find_spec("sglang")
            if spec is None:
                raise unittest.SkipTest(
                    "Set SGLANG10_SOURCE to the stock 1.0.0 sglang/ directory"
                )
            base = Path(spec.origin).parent
        if not re.search(
            r"^__version__ = version = ['\"]1\.0\.0['\"]",
            (base / "_version.py").read_text(),
            re.M,
        ):
            raise AssertionError(f"Expected SGLang 1.0.0 at {base}")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = base
        cls.tree = Path(tmp.name) / "sglang"
        targets = {path for patch in PATCHES for path in patch_paths(patch)}
        if os.getenv("SGLANG10_PYTHON"):
            # Real imports need the whole package, including package data.
            shutil.copytree(
                base,
                Path(tmp.name) / "frontend" / "sglang",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            cls.frontend = Path(tmp.name) / "frontend" / "sglang"
            subprocess.run(
                [
                    "patch",
                    "--batch",
                    "--forward",
                    "--fuzz=0",
                    "-p1",
                    "-i",
                    str(PATCHES[0]),
                ],
                cwd=cls.frontend,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        for path in targets:
            dest = cls.tree / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / path, dest)
        for patch in PATCHES:
            files = patch_paths(patch)
            cmd = ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)]
            for options in (["--dry-run"], []):
                result = subprocess.run(
                    cmd + options,
                    cwd=cls.tree,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                if result.returncode or re.search(
                    r"offset|fuzz|reversed", result.stdout, re.I
                ):
                    raise AssertionError(result.stdout)
                for path in files:
                    data = (cls.tree / path).read_bytes()
                    if options and data != (base / path).read_bytes():
                        raise AssertionError(f"Dry-run modified {path}")
                    if not options:
                        compile(data, path, "exec")

    def test_frontend_imports(self):
        python = os.getenv("SGLANG10_PYTHON")
        if not python:
            self.skipTest(
                "Set SGLANG10_PYTHON to an interpreter with the wheel dependencies"
            )
        for root in (self.base, self.frontend):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=str(root.parent),
                OMP_NUM_THREADS="1",
            )
            for module in ENTRYPOINTS:
                with self.subTest(module=module, stock=root == self.base):
                    result = subprocess.run(
                        [python, "-B", "-c", IMPORT_PROBE, module, str(root)],
                        env=env,
                        cwd=root.parent,
                        text=True,
                        capture_output=True,
                        timeout=120,
                    )
                    if root == self.base:
                        self.assertNotEqual(
                            result.returncode,
                            0,
                            "Stock did not exercise the GPU-visible branch",
                        )
                        self.assertIn(
                            "CudaTouched: CUDA initialization reached", result.stderr
                        )
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_frontend_startup(self):
        python = os.getenv("SGLANG10_PYTHON")
        if not python:
            self.skipTest("Set SGLANG10_PYTHON to run the live startup tripwire")
        model = os.getenv("SGLANG10_MODEL", "")
        self.assertTrue(
            (Path(model) / "config.json").is_file(),
            "Set SGLANG10_MODEL to the local Qwen3.8-27B FP8 tokenizer/config directory",
        )
        for role in ("stock", "inject", "single", "multi"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as scratch:
                root = self.base if role == "stock" else self.frontend
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTHONPATH=str(root.parent),
                    OMP_NUM_THREADS="1",
                    HF_HUB_OFFLINE="1",
                    SGLANG_FORCE_CONFIDENTIAL_COMPUTE="0",
                    SGLANG_AUTO_NUMA_BIND="0",
                    TMPDIR=scratch,
                    SGLANG10_MODEL=str(Path(model).resolve()),
                )
                result = subprocess.run(
                    [python, "-B", __file__, "--startup-probe", role, str(root)],
                    cwd=scratch,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                self.assertIn("parsed", result.stdout, result.stderr)
                if role in ("stock", "inject"):
                    self.assertNotEqual(result.returncode, 0)
                    marker = (
                        "CudaTouched: CUDA initialization reached"
                        if role == "stock"
                        else "Frontend swallowed CUDA initialization"
                    )
                    self.assertIn(marker, result.stderr)
                    self.assertIn(
                        "expert_pack_hook" if role == "stock" else "regression",
                        result.stderr,
                    )
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"ready {role}", result.stdout)

    def test_mm_processor_discovery_fallbacks(self):
        name = "Qwen3_5ForConditionalGeneration"
        env = Mock()
        mm = SimpleNamespace(enable_token_space_processor=False)
        legacy = {}
        env_mod = "sglang.srt.environ"
        qwen_mod = "sglang.srt.multimodal.processors.qwen_vl"
        processor = object()
        select = upstream_function(
            self.tree,
            "srt/managers/multimodal_processor.py",
            "builtin_tokenizer_processor",
            dict(
                PROCESSOR_MAPPING=legacy,
                QWEN_VL_MODEL_MODULES={name: "qwen3_5"},
                get_mm=lambda: mm,
            ),
        )
        for arches, registered, extension, token_space, direct in (
            ([name], False, None, False, True),
            ([name], True, None, False, False),
            ([name], False, "example.processors", False, False),
            ([name], False, None, True, False),
            (["Other", name], False, None, False, False),
            (["Other"], False, None, False, False),
        ):
            with self.subTest(
                arches=arches,
                registered=registered,
                extension=extension,
                token_space=token_space,
            ):
                legacy.clear()
                if registered:
                    legacy["custom"] = object()
                mm.enable_token_space_processor = token_space
                env.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.get.return_value = extension
                with patch.dict(
                    sys.modules,
                    {
                        env_mod: SimpleNamespace(envs=env),
                        qwen_mod: SimpleNamespace(QwenVLImageProcessor=processor)
                        if direct
                        else None,
                    },
                ):
                    self.assertIs(
                        select(SimpleNamespace(architectures=arches)),
                        processor if direct else None,
                    )

    def test_dispatch_preserves_multimodal_and_text_transport(self):
        send = upstream_function(
            self.tree,
            "srt/managers/tokenizer_manager.py",
            "_send_one_request",
            {},
            owner="TokenizerManager",
        )
        module = "sglang.srt.managers.mm_utils"
        for has_mm in (False, True):
            with self.subTest(multimodal=has_mm):
                manager = Mock(canary_info_hook=None, encoder_dispatch_ready={})
                manager._skip_dispatch_if_aborted.return_value = False
                manager.cuda_vmm_feature_transport.prepare_for_dispatch_async = (
                    AsyncMock(return_value=[])
                )
                req = Mock(mm_inputs=object() if has_mm else None)
                wrapped = Mock()
                wrap = Mock(return_value=wrapped)
                modules = {
                    module: SimpleNamespace(wrap_shm_features=wrap) if has_mm else None
                }
                with patch.dict(sys.modules, modules):
                    asyncio.run(send(manager, req))
                if has_mm:
                    wrap.assert_called_once_with(req)
                manager.cuda_vmm_feature_transport.prepare_for_dispatch_async.assert_awaited_once_with(
                    (req.mm_inputs,)
                )
                manager.positional_embeds_transport.prepare_for_dispatch.assert_called_once_with(
                    (req,)
                )
                manager._dispatch_to_scheduler.assert_called_once_with(
                    wrapped if has_mm else req
                )

    def test_runner_marks_only_its_capture_owner(self):
        path = "srt/speculative/eagle_draft_extend_cuda_graph_runner.py"
        runner = ast.parse((self.tree / path).read_text())
        funcs = {f.name: f for f in ast.walk(runner) if isinstance(f, ast.FunctionDef)}
        capture = ast.unparse(funcs["run_once"])
        self.assertIn(
            "self.draft_extend_attn_backend.init_forward_metadata_in_graph(forward_batch)",
            capture,
        )
        execute = ast.unparse(funcs["execute"])
        marker = execute.index(
            "captured_metadata_backend=self.draft_extend_attn_backend"
        )
        prepare = execute.index(
            "self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)"
        )
        replay = execute.index("self._replay_graph(")
        self.assertLess(marker, prepare)
        self.assertLess(prepare, replay)

    def test_decode_bookkeeping(self):
        allocate = "srt/mem_cache/allocation.py"
        size = upstream_function(
            self.base,
            "srt/mem_cache/allocation_sizing.py",
            "decode_alloc_lens",
            {"get_decode_reserve": lambda: 8},
        )
        check = upstream_function(
            self.tree, allocate, "check_spec_decode_row_width", {}
        )

        class Ledger(SimpleNamespace):
            allocate_spec_decode = upstream_function(
                self.base,
                "srt/managers/schedule_batch.py",
                "allocate_spec_decode",
                {},
                owner="ReqKvInfo",
            )

        for page, rows, width, mirrored, penalize, expected in (
            (64, [(50, 64), (90, 128)], 128, False, True, 0),
            (64, [(50, 64), (90, 128)], 128, True, False, 0),
            (1, [(8, 16)], 16, False, False, 0),
            (1, [(10, 16)], 18, True, True, 2),
            (64, [(62, 64), (90, 128)], 128, False, True, 64),
            (64, [(62, 64)], 128, False, True, 64),
            (64, [(50, 64)], 63, False, True, "overflow"),
            (64, [(62, 64)], 127, True, False, "overflow"),
        ):
            with self.subTest(page=page, rows=rows, width=width, mirrored=mirrored):
                calls = []

                class Vector(list):
                    def to(self, *, device, non_blocking):
                        self_test.assertEqual((device, non_blocking), ("fake", True))
                        calls.append("copy")
                        return self

                    def tolist(self):
                        return list(self)

                    def max(self):
                        return max(self)

                self_test = self

                def tensor(values, *, dtype, device):
                    self.assertEqual((dtype, device), ("int32", "cpu"))
                    calls.append("tensor")
                    return Vector(values)

                paged = Mock()
                slots = Mock()
                write = Mock()
                alloc = upstream_function(
                    self.tree,
                    allocate,
                    "alloc_for_spec_decode",
                    dict(
                        check_spec_decode_row_width=check,
                        alloc_token_slots=slots,
                        get_last_loc=Mock(),
                        _device_type=lambda batch: "fake",
                        ALLOC_EXTEND_FUNCS={"fake": paged},
                        assign_req_to_token_pool_func=write,
                    ),
                )

                prepare = upstream_function(
                    self.tree,
                    "srt/speculative/eagle_utils.py",
                    "eagle_prepare_for_decode",
                    dict(
                        torch=SimpleNamespace(tensor=tensor, int32="int32"),
                        alloc_for_spec_decode=alloc,
                        decode_alloc_lens=size,
                        check_spec_decode_row_width=check,
                    ),
                )
                reqs = [
                    SimpleNamespace(
                        kv=Ledger(kv_allocated_len=a, kv_committed_len=c),
                        decode_batch_idx=4,
                    )
                    for c, a in rows
                ]
                batch = SimpleNamespace(
                    reqs=reqs,
                    device="fake",
                    tree_cache=SimpleNamespace(
                        token_to_kv_pool_allocator=SimpleNamespace(page_size=page)
                    ),
                    hisparse_coordinator=None,
                    req_pool_indices=object(),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=SimpleNamespace(shape=(8, width))
                    ),
                    token_to_kv_pool_allocator=SimpleNamespace(page_size=page),
                    sampling_info=SimpleNamespace(
                        penalizer_orchestrator=SimpleNamespace(is_required=penalize)
                    ),
                    seq_lens_cpu=[] if mirrored else None,
                    max_seq_len_host=-1,
                    maybe_evict_swa=lambda: calls.append("evict"),
                    cumulate_penalty_output_tokens=lambda: calls.append("penalty"),
                )
                if expected == "overflow":
                    with self.assertRaisesRegex(RuntimeError, "req_to_token row width"):
                        prepare(batch)
                else:
                    prepare(batch)
                self.assertEqual(
                    calls[: 1 + penalize], ["evict"] + ["penalty"] * penalize
                )
                self.assertEqual([r.decode_batch_idx for r in reqs], [5] * len(reqs))
                self.assertEqual(
                    batch.max_seq_len_host, -1 if mirrored else max(a for _, a in rows)
                )
                need = any(c + 8 > a for c, a in rows)
                self.assertEqual(calls.count("tensor"), 2 * need)
                self.assertEqual(calls.count("copy"), 2 * need)
                grew = need and expected != "overflow"
                self.assertEqual(write.call_count, int(grew))
                self.assertEqual(slots.call_count, int(grew and page == 1))
                self.assertEqual(paged.call_count, int(grew and page > 1))
                if grew:
                    self.assertEqual(
                        (slots if page == 1 else paged).call_args.args[-1], expected
                    )
                for r, (c, a) in zip(reqs, rows):
                    self.assertEqual(r.kv.kv_committed_len, c)
                    end = max(a, ((c + 8 + page - 1) // page) * page) if grew else a
                    self.assertEqual(r.kv.kv_allocated_len, end)

    def test_replay_selects_the_captured_bucket_and_preserves_fallbacks(self):
        path = "srt/layers/attention/flashattention_backend.py"

        class FlashAttentionBackend:
            pass

        namespace = {
            "FlashAttentionBackend": FlashAttentionBackend,
            "assert_buffer_fits": upstream_function(
                self.base, "kernels/ops/attention/utils.py", "assert_buffer_fits", {}
            ),
        }
        for name in (
            "draft_extend_metadata_captured_in_graph",
            "_init_full_cg_decode_metadata",
        ):
            setattr(
                FlashAttentionBackend,
                name,
                upstream_function(
                    self.tree, path, name, namespace, owner="FlashAttentionBackend"
                ),
            )
        for case in (
            "static",
            "mapped_swa",
            "unmapped_swa",
            "translated",
            "sharded",
            "fa4",
            "upgraded",
            "encoder",
            "encoder_lengths",
            "wrapper",
            "ordinary",
            "subclass",
            "other_mode",
        ):
            with self.subTest(case=case):
                cls = (
                    type("VendorFA", (FlashAttentionBackend,), {})
                    if case == "subclass"
                    else FlashAttentionBackend
                )
                b = cls()
                b.fa_impl_ver = 4 if case == "fa4" else 3
                b.fa3_upgrades_to_fa4 = case == "upgraded"
                b.needs_cpu_seq_lens = case == "sharded"
                b.is_encoder_decoder = case == "encoder"
                b.use_sliding_window_kv_pool = case in ("mapped_swa", "unmapped_swa")
                b.runner_ids = SimpleNamespace(is_translating=case == "translated")
                b.token_to_kv_pool = SimpleNamespace(
                    full_to_swa_index_mapping=None
                    if case == "unmapped_swa"
                    else object()
                )
                b._capture_unified_verify_metadata = lambda fb: False
                b._apply_cuda_graph_metadata = Mock()
                b.max_context_len = 140032
                bucket = SimpleNamespace(page_table=object())
                page_table = bucket.page_table
                b.draft_extend_metadata = {4: bucket}
                b.forward_metadata = object()
                fb = SimpleNamespace(
                    batch_size=4,
                    req_pool_indices=object(),
                    seq_lens=object(),
                    encoder_lens=object() if case == "encoder_lengths" else None,
                    forward_mode=SimpleNamespace(
                        is_draft_extend_v2=lambda: case != "other_mode"
                    ),
                    spec_info=SimpleNamespace(extend_seq_lens_cpu=[1, 3, 2, 4]),
                    iteration_ids=object(),
                    ragged_verify_layout=None,
                    seq_lens_cpu=object(),
                )
                if b.use_sliding_window_kv_pool:
                    fb.out_cache_loc = object()
                    physical_slots = SimpleNamespace(shape=(12,))
                    b._get_swa_write_locations = Mock(return_value=physical_slots)
                    b.cuda_graph_swa_out_cache_loc = MagicMock(shape=(16,))
                if case != "ordinary":
                    fb.captured_metadata_backend = object() if case == "wrapper" else b
                b._init_full_cg_decode_metadata(fb, in_capture=False)
                if b.use_sliding_window_kv_pool:
                    b._get_swa_write_locations.assert_called_once_with(fb)
                    b.cuda_graph_swa_out_cache_loc[12:].zero_.assert_called_once()
                    b.cuda_graph_swa_out_cache_loc[:12].copy_.assert_called_once_with(
                        physical_slots
                    )
                if case in ("static", "mapped_swa"):
                    b._apply_cuda_graph_metadata.assert_not_called()
                    self.assertIs(b.forward_metadata, bucket)
                    self.assertIs(bucket.page_table, page_table)
                    self.assertEqual(
                        (bucket.max_seq_len_k, bucket.max_seq_len_q), (140032, 4)
                    )
                    self.assertIsNone(b.forward_metadata_spec_decode_expand)
                else:
                    b._apply_cuda_graph_metadata.assert_called_once()
                    self.assertIs(
                        b._apply_cuda_graph_metadata.call_args.kwargs["plan"],
                        fb.iteration_ids,
                    )

    def test_legacy_exports_resolve_on_demand(self):
        lazy_exports = upstream_function(
            self.tree, "_lazy_import.py", "lazy_exports", {}
        )
        public = {"__name__": "frontend", "Existing": 42}
        get = lazy_exports(public, Path="pathlib:Path")
        self.assertCountEqual(get("__all__"), ["Existing", "Path"])
        self.assertNotIn("Path", public)
        self.assertIs(get("Path"), Path)
        self.assertIs(public["Path"], Path)
        self.assertCountEqual(get("__all__"), ["Existing", "Path"])
        with self.assertRaises(AttributeError):
            get("missing")

    def test_platform_plugin_resolution(self):
        path = "srt/platforms/__init__.py"
        for selected, installed, resolved in (
            ("", False, None),
            ("selected", False, None),
            ("", True, None),
            ("", False, object()),
        ):
            with self.subTest(
                selected=selected, installed=installed, resolved=resolved
            ):
                resolve = Mock(
                    return_value=SimpleNamespace(is_out_of_tree=lambda: True)
                )
                fn = upstream_function(
                    self.tree,
                    path,
                    "is_out_of_tree_platform",
                    dict(
                        envs=SimpleNamespace(
                            SGLANG_PLATFORM=SimpleNamespace(get=lambda: selected)
                        ),
                        _current_platform=resolved,
                        _has_platform_plugins=lambda: installed,
                        get_current_platform=resolve,
                    ),
                )
                expected = bool(selected or installed or resolved)
                self.assertEqual(fn(), expected)
                self.assertEqual(resolve.call_count, int(expected))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--startup-probe"]:
        startup_probe(*sys.argv[2:])
    else:
        unittest.main()
