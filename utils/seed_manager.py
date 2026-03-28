import logging
import os
import random
from contextlib import contextmanager
from typing import Any, Dict

import numpy as np
import torch


class SeedManager:
    """
    Менеджер для управления seed'ами и обеспечения воспроизводимости
    """

    def __init__(self, seed: int = 42, deterministic: bool = True):
        self.seed = seed
        self.deterministic = deterministic
        self.logger = logging.getLogger(__name__)

    def set_all_seeds(self, log_seed_status: bool = True):
        """Устанавливает все возможные seed'ы"""
        self._set_basic_seeds()
        self._set_pytorch_seeds()
        self._set_cuda_seeds()
        self._set_mps_seeds()
        if log_seed_status:
            self._log_seed_status()

    def _set_basic_seeds(self):
        """Устанавливает базовые seed'ы Python и NumPy"""
        random.seed(self.seed)
        os.environ["PYTHONHASHSEED"] = str(self.seed)
        np.random.seed(self.seed)
        self.logger.debug(f"Базовые seed'ы установлены: {self.seed}")

    def _set_pytorch_seeds(self):
        """Устанавливает seed'ы для PyTorch CPU"""
        torch.manual_seed(self.seed)
        self.logger.debug(f"PyTorch CPU seed установлен: {self.seed}")

    def _set_cuda_seeds(self):
        """Устанавливает seed'ы для CUDA"""
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

            if self.deterministic:
                self._configure_cuda_deterministic()

            self.logger.debug(f"CUDA seeds установлены: {self.seed}")

    def _configure_cuda_deterministic(self):
        """Настраивает детерминированные вычисления на CUDA"""
        import torch.backends.cudnn as cudnn

        cudnn.deterministic = True
        cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        try:
            torch.use_deterministic_algorithms(True)
        except Exception as e:
            self.logger.warning(f"Не удалось включить детерминированные алгоритмы: {e}")

    def _set_mps_seeds(self):
        """Устанавливает seed'ы для MPS (Apple Silicon)"""
        if torch.backends.mps.is_available():
            try:
                torch.mps.manual_seed(self.seed)
                self.logger.debug(f"MPS seed установлен: {self.seed}")
            except AttributeError:
                self.logger.warning("MPS manual_seed не поддерживается в этой версии PyTorch")

    def _log_seed_status(self):
        """Логирует статус установки seed'ов"""
        status = {
            "seed": self.seed,
            "deterministic": self.deterministic,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available(),
            "cudnn_deterministic": (
                torch.backends.cudnn.deterministic if hasattr(torch.backends.cudnn, "deterministic") else None
            ),
            "cudnn_benchmark": torch.backends.cudnn.benchmark if hasattr(torch.backends.cudnn, "benchmark") else None,
        }

        self.logger.info(f"Seed status: {status}")

    def get_current_state(self) -> Dict[str, Any]:
        """Возвращает текущее состояние seed'ов для проверки"""
        state = {
            "python_random": random.getstate(),
            "numpy_random": np.random.get_state(),
            "torch_random": torch.get_rng_state(),
        }

        if torch.cuda.is_available():
            state["cuda_random"] = torch.cuda.get_rng_state_all()

        return state

    def restore_state(self, state: Dict[str, Any]):
        """Восстанавливает состояние seed'ов"""
        if "python_random" in state:
            random.setstate(state["python_random"])
        if "numpy_random" in state:
            np.random.set_state(state["numpy_random"])
        if "torch_random" in state:
            torch.set_rng_state(state["torch_random"])
        if "cuda_random" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_random"])

    @staticmethod
    @contextmanager
    def non_deterministic_context():
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            if was_deterministic:
                torch.use_deterministic_algorithms(False)
            yield
        finally:
            if was_deterministic:
                torch.use_deterministic_algorithms(True)


# Настройка логирования
logging.basicConfig(level=logging.INFO)
