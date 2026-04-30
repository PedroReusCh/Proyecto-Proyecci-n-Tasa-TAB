import os
import random
import numpy as np

def set_global_seed(seed: int = 42):
    """
    Fija las semillas aleatorias para garantizar reproducibilidad en los modelos.
    """
    # 1. Configurar la semilla de hash de Python (debe establecerse antes de que se inicie Python,
    # pero la seteamos aquí por si algún subproceso la respeta).
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # 2. Semillas core
    random.seed(seed)
    np.random.seed(seed)
    
    # 3. TensorFlow
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

    # 4. PyTorch
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
