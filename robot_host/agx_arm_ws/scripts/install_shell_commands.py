"""Add one workspace source command to ~/.bashrc, preserving a backup."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import stat
import tempfile


def install(target):
    workspace = Path(__file__).resolve().parents[1]
    commands = workspace / 'piper_commands.bash'
    if not commands.is_file():
        raise FileNotFoundError(commands)
    block = '# BEGIN PIPER COMMANDS\nsource ' + shlex.quote(str(commands)) + '\n# END PIPER COMMANDS\n'
    original = target.read_text() if target.exists() else ''
    begin, end = '# BEGIN PIPER COMMANDS', '# END PIPER COMMANDS'
    if begin in original:
        left = original.index(begin)
        right = original.find(end, left)
        if right < 0:
            raise ValueError('Incomplete existing PiPER block; refusing to overwrite .bashrc')
        right += len(end)
        if original[right:right + 1] == '\n':
            right += 1
        updated = original[:left] + block + original[right:]
    else:
        updated = original.rstrip('\n') + '\n\n' + block
    if updated == original:
        print('Already installed: ' + str(target))
        return
    backups = workspace / '.bashrc_backups'
    backups.mkdir(exist_ok=True)
    backup = backups / ('bashrc_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.write_text(original)
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o644
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=target.parent, prefix='.piper_bashrc_', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(updated)
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print('Installed: ' + str(target))
    print('Backup: ' + str(backup))
    print('Run: source ' + str(target))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bashrc', type=Path, default=Path.home() / '.bashrc')
    args = parser.parse_args()
    try:
        install(args.bashrc.expanduser())
    except (OSError, ValueError) as exc:
        parser.exit(1, 'Cannot update ' + str(args.bashrc) + ': ' + str(exc) + '\n')
