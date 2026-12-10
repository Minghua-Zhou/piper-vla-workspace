"""Opt-in custom config registration, without changing the user's OpenPI checkout."""
import dataclasses
import os
from pathlib import Path
import runpy
import sys


def register():
    from .lerobot_export import official_api
    official_api('openpi-v2.1')
    import openpi.training.config as config
    import openpi.models.pi0_config as pi0_config
    import openpi.training.weight_loaders as loaders
    from openpi import transforms
    from .adapter import PiperInputs, PiperOutputs

    @dataclasses.dataclass(frozen=True)
    class PiperDataConfig(config.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            repack = transforms.Group(inputs=[transforms.RepackTransform({
                'observation/image': os.environ.get('PIPER_GLOBAL_IMAGE_KEY', 'observation.images.global'),
                'observation/wrist_image': 'observation.images.wrist',
                'observation/state': 'observation.state', 'actions': 'action', 'prompt': 'prompt'})])
            # Store absolute targets in LeRobot; train joints as delta to chunk's first state.
            # The gripper remains absolute. Inference converts the six joints back to absolute.
            mask = transforms.make_bool_mask(6, -1)
            data = transforms.Group(inputs=[PiperInputs(), transforms.DeltaActions(mask)],
                                    outputs=[transforms.AbsoluteActions(mask), PiperOutputs()])
            return dataclasses.replace(self.create_base_config(assets_dirs, model_config),
                repack_transforms=repack, data_transforms=data,
                model_transforms=config.ModelTransformFactory()(model_config),
                action_sequence_keys=('action',), prompt_from_task=True)

    entry = config.TrainConfig(name='pi05_piper',
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=10),
        data=PiperDataConfig(repo_id=os.environ.get('PIPER_REPO_ID', 'local/piper_demo')),
        assets_base_dir='/home/minghuaz/pan1/piper_data/openpi_assets',
        checkpoint_base_dir='/home/minghuaz/pan1/piper_data/checkpoints',
        weight_loader=loaders.CheckpointWeightLoader('gs://openpi-assets/checkpoints/pi05_base/params'),
        batch_size=8, num_train_steps=20_000)
    # _CONFIGS_DICT is the registry used by this exact local checkout's get_config and cli.
    config._CONFIGS_DICT[entry.name] = entry
    return entry


def main():
    root = Path(os.environ.get('OPENPI_ROOT', '/home/minghuaz/pan1/openpi'))
    if len(sys.argv) < 2 or sys.argv[1] not in ('stats', 'train', 'serve'):
        raise SystemExit('Usage: python -m piper_capture.openpi_config {stats|train|serve} [OpenPI script arguments]')
    action = sys.argv.pop(1)
    register()
    script = {'stats': 'compute_norm_stats.py', 'train': 'train.py', 'serve': 'serve_policy.py'}[action]
    runpy.run_path(str(root / 'scripts' / script), run_name='__main__')


if __name__ == '__main__':
    main()
