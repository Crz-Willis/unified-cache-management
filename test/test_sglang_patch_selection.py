"""Version and opt-in behavior without an installed SGLang package."""

import importlib
import importlib.abc
import importlib.metadata
import logging
import os
import sys
import types
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from common.sglang_utils import load_source

patch_module = load_source(
    "ucm/integration/sglang/patch/apply_patch.py",
    importlib=importlib,
    os=os,
    init_logger=lambda name: logging.getLogger(name),
    install_cache_match_logging=Mock(),
)
boot_module = load_source(
    "ucm/integration/sglang/patch/boot_patch.py", importlib=importlib, sys=sys
)


class PatchSelectionTest(unittest.TestCase):
    def setUp(self):
        patch_module.install_cache_match_logging.reset_mock()
        self.env = patch.dict(os.environ, {"ENABLE_UCM_PATCH": "1"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_release_suffixes_select_the_base_patch(self):
        for version, expected in (
            ("0.5.20", "v0520"),
            ("0.5.21", "v0521"),
            ("0.5.22+build", "v0521"),
            ("0.5.21rc1", "v0521"),
            ("0.5.21.post1", "v0521"),
            (" 0.5.22rc1+build ", "v0521"),
            ("0.5.20.post1+build", "v0520"),
            ("0.5.19.post1", None),
            ("0.5.18", None),
        ):
            with self.subTest(version=version):
                self.assertEqual(patch_module.patch_package_for(version), expected)

    def test_disabled_hook_does_not_probe_framework(self):
        os.environ["ENABLE_UCM_PATCH"] = "0"
        with patch.object(importlib.metadata, "version") as version:
            patch_module.apply_all_patches()
        version.assert_not_called()
        patch_module.install_cache_match_logging.assert_not_called()

    def test_unsupported_version_does_not_break_import(self):
        for version in ("0.5.18", "0.5.19.post1", "0.5.99rc1"):
            with (
                self.subTest(version=version),
                patch.object(importlib.metadata, "version", return_value=version),
                patch.object(
                    patch_module, "_has_native_external_linker", return_value=False
                ),
                patch.object(importlib, "import_module") as importer,
                self.assertLogs(patch_module.logger, level="WARNING"),
                patch.dict(
                    sys.modules,
                    {"ucm.integration.sglang.patch.apply_patch": patch_module},
                ),
            ):
                framework = types.SimpleNamespace()
                loader = Mock()
                loader.exec_module.side_effect = lambda module: setattr(
                    module, "existing_backend", True
                )
                boot_module._SGLangPatchLoader(loader).exec_module(framework)
                self.assertTrue(framework.existing_backend)
                importer.assert_not_called()
                patch_module.install_cache_match_logging.assert_not_called()

    def test_supported_patch_runs(self):
        for version, package in (
            ("0.5.20", "v0520"),
            ("0.5.21", "v0521"),
            ("0.5.22", "v0521"),
            ("0.5.21rc1", "v0521"),
            ("0.5.21.post1+build", "v0521"),
        ):
            with (
                self.subTest(version=version),
                patch.object(importlib.metadata, "version", return_value=version),
                patch.object(
                    patch_module, "_has_native_external_linker", return_value=False
                ),
                patch.object(
                    importlib,
                    "import_module",
                    return_value=types.SimpleNamespace(apply=Mock()),
                ) as importer,
            ):
                patch_module.install_cache_match_logging.reset_mock()
                importer.return_value.apply.side_effect = (
                    lambda: patch_module.install_cache_match_logging.assert_not_called()
                )
                patch_module.apply_all_patches()
                importer.assert_called_once_with(
                    f"ucm.integration.sglang.patch.{package}"
                )
                importer.return_value.apply.assert_called_once_with()
                patch_module.install_cache_match_logging.assert_called_once_with()

    def test_native_support_installs_logging_without_compatibility_patch(self):
        with (
            patch.object(importlib.metadata, "version", return_value="0.5.99"),
            patch.object(
                patch_module, "_has_native_external_linker", return_value=True
            ),
            patch.object(importlib, "import_module") as importer,
        ):
            patch_module.apply_all_patches()
            importer.assert_not_called()
            patch_module.install_cache_match_logging.assert_called_once_with()

    def test_supported_patch_failure_is_not_hidden(self):
        with (
            patch.object(importlib.metadata, "version", return_value="0.5.22"),
            patch.object(
                patch_module, "_has_native_external_linker", return_value=False
            ),
            patch.object(
                importlib, "import_module", side_effect=ValueError("API drift")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to apply"):
                patch_module.apply_all_patches()
            patch_module.install_cache_match_logging.assert_not_called()

    def test_explicit_version_pin_still_fails(self):
        os.environ["UCM_SGLANG_VERSION"] = "0.5.22"
        with patch.object(importlib.metadata, "version", return_value="0.5.21"):
            with self.assertRaisesRegex(RuntimeError, "version mismatch"):
                patch_module.apply_all_patches()

    def test_missing_distribution_skips_patch(self):
        with (
            patch.object(
                importlib.metadata,
                "version",
                side_effect=importlib.metadata.PackageNotFoundError,
            ),
            self.assertLogs(patch_module.logger, level="WARNING"),
        ):
            patch_module.apply_all_patches()

    def test_layerwise_linker_rejects_full_prefill_during_startup_validation(self):
        linker_config = load_source(
            "ucm/integration/sglang/patch/v0520/linker_config.py"
        )
        args_patch = load_source(
            "ucm/integration/sglang/patch/v0520/server_args_patch.py",
            UnifiedCacheLinkerConfig=linker_config.UnifiedCacheLinkerConfig,
            deepcopy=deepcopy,
        )
        validate = Mock()

        class ServerArgs:
            @classmethod
            def from_cli_args(cls, args):
                return cls()

            def check_server_args(self):
                validate()

        server_args_module = types.SimpleNamespace(
            ServerArgs=ServerArgs, add_cli_args_from_dataclass=Mock(_ucm_patched=False)
        )
        modules = {
            "sglang.srt": types.SimpleNamespace(server_args=server_args_module),
            "sglang.srt.arg_groups.overrides": types.SimpleNamespace(
                resolving_view=lambda args: args.resolved
            ),
            "sglang.srt.model_executor.cuda_graph_config": types.SimpleNamespace(
                Backend=types.SimpleNamespace(FULL="full")
            ),
        }

        with patch.dict(sys.modules, modules):
            args_patch.apply()
            for linker, enabled, prefill, rejects in (
                ("UcmLayerWiseLinker", True, "full", True),
                ("UcmLayerWiseLinker", True, "breakable", False),
                ("UcmLayerWiseLinker", True, "tc_piecewise", False),
                ("UcmLayerWiseLinker", True, "disabled", False),
                ("UcmDirectLinker", True, "full", False),
                ("UcmLayerWiseLinker", False, "full", False),
            ):
                with self.subTest(linker=linker, enabled=enabled, prefill=prefill):
                    validate.reset_mock()
                    cli = types.SimpleNamespace(
                        enable_unified_cache_external_linker=enabled,
                        unified_cache_external_linker_backend="dynamic",
                        unified_cache_external_linker_config={
                            "linker": linker,
                            "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
                        },
                    )
                    args = ServerArgs.from_cli_args(cli)
                    args.resolved = types.SimpleNamespace(
                        enable_unified_cache_external_linker=enabled,
                        unified_cache_external_linker_backend="dynamic",
                        cuda_graph_config=types.SimpleNamespace(
                            prefill=types.SimpleNamespace(backend=prefill),
                            decode=types.SimpleNamespace(backend="full"),
                        ),
                    )
                    if rejects:
                        with self.assertRaisesRegex(
                            ValueError, r"--cuda-graph-backend-prefill=full"
                        ):
                            args.check_server_args()
                        validate.assert_not_called()
                    else:
                        args.check_server_args()
                        validate.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
