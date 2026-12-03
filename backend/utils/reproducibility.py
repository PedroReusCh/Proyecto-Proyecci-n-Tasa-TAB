import os
import random
import numpy as np


def create_numpy_rng(seed: int = 42) -> np.random.Generator:
    """
    Crea un generador aislado de NumPy (`np.random.default_rng`) para evitar
    contención sobre el estado global en ejecuciones concurrentes.
    Nota: `PYTHONHASHSEED` debe configurarse en el entorno antes de iniciar Python
    (p. ej. en `Dockerfile.backend` e `Iniciar_TAB_AutoML.bat`).
    """
    return np.random.default_rng(int(seed))


def create_torch_generator(seed: int = 42):
    """Crea un `torch.Generator` aislado inicializado con la semilla indicada."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def set_global_seed(seed: int = 42):
    """
    Fija las semillas aleatorias y modos deterministas en CPU/GPU para garantizar
    reproducibilidad en todos los modelos del torneo AutoML.
    Nota: `PYTHONHASHSEED` solo tiene efecto sobre el hashing de Python si se define
    antes de lanzar el proceso (`Dockerfile.backend` / `Iniciar_TAB_AutoML.bat`).
    """
    seed_int = int(seed)
    # 1. Configurar la semilla de hash de Python (informativo para subprocesos hijos)
    os.environ["PYTHONHASHSEED"] = str(seed_int)

    # 2. Semillas core
    random.seed(seed_int)
    np.random.seed(seed_int)

    # 3. TensorFlow
    try:
        import tensorflow as tf

        tf.random.set_seed(seed_int)
        if hasattr(tf, "keras") and hasattr(tf.keras, "utils") and hasattr(tf.keras.utils, "set_random_seed"):
            tf.keras.utils.set_random_seed(seed_int)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except ImportError:
        pass

    # 4. PyTorch
    try:
        import torch

        torch.manual_seed(seed_int)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
