import pytest
import numpy as np
import random
import tensorflow as tf
import torch
import sys
from backend.utils.reproducibility import set_global_seed

def test_set_global_seed_numpy():
    set_global_seed(42)
    val1 = np.random.rand()
    
    set_global_seed(42)
    val2 = np.random.rand()
    
    assert val1 == val2

def test_set_global_seed_random():
    set_global_seed(42)
    val1 = random.random()
    
    set_global_seed(42)
    val2 = random.random()
    
    assert val1 == val2

def test_set_global_seed_tensorflow():
    set_global_seed(42)
    val1 = tf.random.uniform([1]).numpy()[0]
    
    set_global_seed(42)
    val2 = tf.random.uniform([1]).numpy()[0]
    
    assert val1 == val2

def test_set_global_seed_torch():
    set_global_seed(42)
    val1 = torch.rand(1).item()
    
    set_global_seed(42)
    val2 = torch.rand(1).item()
    
    assert val1 == val2

def test_set_global_seed_tensorflow_import_error(monkeypatch):
    import builtins
    real_import = builtins.__import__
    def mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'tensorflow':
            raise ImportError("Mocked ImportError for tf")
        return real_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, '__import__', mock_import)
    
    # Should run without crashing
    set_global_seed(42)

def test_set_global_seed_torch_import_error(monkeypatch):
    import builtins
    real_import = builtins.__import__
    def mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'torch':
            raise ImportError("Mocked ImportError for torch")
        return real_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, '__import__', mock_import)
    
    # Should run without crashing
    set_global_seed(42)

def test_set_global_seed_torch_cuda(monkeypatch):
    # Mock cuda is_available
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    
    # Mock manual_seed_all just in case
    called = []
    monkeypatch.setattr(torch.cuda, 'manual_seed_all', lambda x: called.append(x))
    
    set_global_seed(42)
    assert 42 in called
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
