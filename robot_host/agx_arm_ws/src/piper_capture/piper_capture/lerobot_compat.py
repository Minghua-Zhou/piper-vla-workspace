"""Narrow PyAV 19 bridge for the upstream 2025 dataset API's video metadata reader.

PyAV 19 returns AVRational (float-able, not int-able) for base_rate.
Keep upstream code unchanged; the writer still owns all schema and disk I/O.
"""


def install_pyav19_bridge(dataset_module):
    import av
    if int(av.__version__.split('.')[0]) < 19:
        return False
    import importlib
    video_module = importlib.import_module(dataset_module.__package__ + '.video_utils')
    if not getattr(av.open, '_piper_pyav19', False):
        original_open = av.open

        def open_compatible(*args, **kwargs):
            # torchvision 0.22 still passes this keyword removed by PyAV 19.
            if kwargs.get('metadata_errors') == 'ignore':
                kwargs.pop('metadata_errors')
            return original_open(*args, **kwargs)

        open_compatible._piper_pyav19 = True
        av.open = open_compatible
    if getattr(video_module.get_video_info, '_piper_pyav19', False):
        return True
    original = video_module.get_video_info

    def get_video_info(path, *args, **kwargs):
        try:
            return original(path, *args, **kwargs)
        except TypeError as error:
            if 'AVRational' not in str(error):
                raise
        with av.open(str(path), 'r') as container:
            stream = container.streams.video[0]
            rate = stream.base_rate
            fps = rate.numerator / rate.denominator
            if int(fps) != fps:
                raise ValueError('PiPER exports require integer video FPS')
            result = {'video.height': stream.height, 'video.width': stream.width,
                'video.codec': stream.codec.canonical_name, 'video.pix_fmt': stream.pix_fmt,
                'video.is_depth_map': False, 'video.fps': int(fps),
                'video.channels': video_module.get_video_pixel_channels(stream.pix_fmt)}
        result.update(video_module.get_audio_info(path))
        av.logging.restore_default_callback()
        return result

    get_video_info._piper_pyav19 = True
    video_module.get_video_info = get_video_info
    dataset_module.get_video_info = get_video_info
    return True
