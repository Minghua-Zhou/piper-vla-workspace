from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE/'piper_joycon'), str(SOURCE/'piper_dualsense'), str(SOURCE/'piper_capture')]
