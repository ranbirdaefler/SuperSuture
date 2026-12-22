"""Stand-in for the bninception package that the AIxSuture repository's models.py imports but does not include.
It is only used for the 'Pretrained-Inception-v3' architecture, which Addendum H does not run; using it fails loudly."""


class InceptionV3:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('bninception is not part of the AIxSuture repository; this architecture is not used')
