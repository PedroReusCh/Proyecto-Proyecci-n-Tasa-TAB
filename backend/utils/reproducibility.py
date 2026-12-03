import os
import random
import numpy as np


def set_global_seed(seed: int = 42):
    """
    Fija las semillas aleatorias y modos deterministas en CPU/GPU para garantizar
    reproducibilidad en todos los modelos del torneo AutoML.
    """
    # 1. Configurar la semilla de hash de Python
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 2. Semillas core
    random.seed(seed)
    np.random.seed(seed)

    # 3. TensorFlow
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        if hasattr(tf, "keras") and hasattr(tf.keras, "utils") and hasattr(tf.keras.utils, "set_random_seed"):
            tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except ImportError:
        pass

    # 4. PyTorch
    try:
        import torch

        torch.manual_seed(seed)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
