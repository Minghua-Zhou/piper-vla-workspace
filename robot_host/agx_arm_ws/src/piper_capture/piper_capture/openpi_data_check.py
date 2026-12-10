"""Exercise local OpenPI's real dataset constructor without importing JAX/model code."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .adapter import PiperInputs, model_image_entry
from .common import DATA_ROOT, data_path, write_json
from .lerobot_export import official_api, LEROBOT_REV


def cache_link(bundle, cache_root=None):
    bundle = data_path(bundle)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if manifest['format'] != 'openpi-v2.1':
        raise ValueError('This local OpenPI pin requires v2.1. Use a separate --format openpi-v2.1 dataset.')
    root = data_path(cache_root or DATA_ROOT / 'openpi_cache/lerobot')
    link = root / manifest['repo_id']
    target = bundle / 'lerobot'
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.resolve() != target.resolve():
            raise ValueError('Cache path already refers to another dataset; choose --cache-root: ' + str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    return manifest, root, link


def isolated_function(node, filename, namespace):
    # Future annotations keep model/type-only references unevaluated. The
    # function body is executed verbatim from this machine's OpenPI checkout.
    tree = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(filename), 'exec'), namespace)
    return namespace[node.name]


def check_openpi(args):
    bundle, source = data_path(args.dataset), data_path(args.openpi_root)
    if LEROBOT_REV not in (source / 'pyproject.toml').read_text():
        raise ValueError('OpenPI pin changed; reassess compatibility instead of assuming v2.1')
    manifest, cache_root, link = cache_link(bundle, args.cache_root)
    official_api('openpi-v2.1')
    module = importlib.import_module('lerobot.common.datasets.lerobot_dataset')
    # Both real official constructors use this module constant. OpenPI training
    # gets the same root via HF_LEROBOT_HOME before imports, as documented.
    old_root = module.HF_LEROBOT_HOME
    module.HF_LEROBOT_HOME = cache_root
    filename = source / 'src/openpi/training/data_loader.py'
    loader_node = next(n for n in ast.parse(filename.read_text()).body
                       if isinstance(n, ast.FunctionDef) and n.name == 'create_torch_dataset')
    namespace = {'lerobot_dataset': module}
    try:
        constructor = isolated_function(loader_node, filename, namespace)
        config = SimpleNamespace(repo_id=manifest['repo_id'], action_sequence_keys=('action',), prompt_from_task=False)
        loaded = constructor(config, 10, None)
        sample = loaded[0]
        meta = module.LeRobotDatasetMetadata(manifest['repo_id'])
        prompt_file = source / 'src/openpi/transforms.py'
        prompt_class = next(n for n in ast.parse(prompt_file.read_text()).body
                            if isinstance(n, ast.ClassDef) and n.name == 'PromptFromLeRobotTask')
        method = next(n for n in prompt_class.body if isinstance(n, ast.FunctionDef) and n.name == '__call__')
        prompt_fn = isolated_function(method, prompt_file, {})
        with_prompt = prompt_fn(SimpleNamespace(tasks=meta.tasks), sample)
        transformed = model_image_entry(PiperInputs()({
            'observation/image': sample['observation.images.global'].numpy(),
            'observation/wrist_image': sample['observation.images.wrist'].numpy(),
            'observation/state': sample['observation.state'].numpy(),
            'actions': sample['action'].numpy(), 'prompt': with_prompt['prompt']}), str(source))
        if transformed['actions'].shape != (10, 7) or transformed['state'].shape != (7,):
            raise ValueError('OpenPI PiPER transform dimensions are wrong')
        report = dict(status='passed_data_interface', repo_id=manifest['repo_id'], format='v2.1',
            lerobot_revision=LEROBOT_REV, source_file=str(filename),
            source_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
            cache_root=str(cache_root), cache_link=str(link), cache_has_no_duplicate_rgb=True,
            dataset_frames=len(loaded), task=with_prompt['prompt'], action_chunk=[10, 7],
            state=[7], rgb={k: list(v.shape) for k, v in transformed['image'].items()},
            image_mask={k: bool(v) for k, v in transformed['image_mask'].items()},
            execution='Unmodified local create_torch_dataset body and PromptFromLeRobotTask.__call__ body executed in isolation; actual pinned LeRobot constructors and OpenPI image resize helper.',
            training_verified=False, limitation='JAX is absent in this data environment; full OpenPI module import, tokenizer, norm stats, model weights, optimizer and training were not run.')
        write_json(bundle / 'openpi_data_validation.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    finally:
        module.HF_LEROBOT_HOME = old_root
