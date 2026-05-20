import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Callable, Dict, Optional, Type, Union


class Registry:
    def __init__(self, name: str) -> None:
        self._module_dict: Dict[str, Type] = {}
        self._name = name

    def register_module(self, name: Optional[str] = None, module: Optional[Type] = None) -> Callable:
        if module:
            self._add_module(cls=module, name=name)
            return module

        def _register(cls):
            self._add_module(cls=cls, name=name)
            return cls

        if inspect.isclass(name):
            cls = name
            name = None
            return _register(cls=cls)

        return _register

    def _add_module(self, cls: Type, name: Optional[str] = None) -> None:
        if not inspect.isclass(cls):
            raise TypeError(f"{cls.__name__} is not a class")
        module_name = name if name else cls.__name__
        if module_name in self._module_dict:
            raise KeyError(
                f"{module_name} is already registered in {self._name} " f"at {self._module_dict[module_name]}"
            )
        self._module_dict[module_name] = cls

    def get(self, key: str) -> Type:
        if key not in self._module_dict:
            raise KeyError(f"{key} is not registered in {self._name}. " f"Available: {list(self._module_dict.keys())}")
        return self._module_dict[key]

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self._name}, items={list(self._module_dict.keys())})"

    def discover(self, start_path: Union[str, Path], package_name: Optional[str] = None) -> Dict[str, Type]:
        path = Path(start_path)
        if not path.exists():
            return
        for loader, module_name, is_pkg in pkgutil.iter_modules([str(path)]):
            full_name = f"{package_name}.{module_name}" if package_name else module_name
            try:
                if is_pkg:
                    importlib.import_module(full_name)
            except ModuleNotFoundError:
                raise ImportError(f"{full_name} is not installed in {self._module_dict[module_name]}")


MODELS = Registry("models")
