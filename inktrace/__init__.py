import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from .pemeriksa import PemeriksaDokumen

__all__ = ["PemeriksaDokumen"]
