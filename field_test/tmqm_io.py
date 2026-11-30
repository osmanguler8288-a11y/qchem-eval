#!/usr/bin/env python3
"""tmQM+ pkl 读取层：绕开 pymatgen 版本不兼容。

问题：远端 env 里的 pymatgen 与 pkl 里被序列化的对象不是同一版本。
unpickle 出来的 Molecule / Site 缺 `species_string` / `is_ordered` 等属性，
任何 `.species`、`print(mol)` 都会 AttributeError，连 `repr` 都炸。

办法：自定义 Unpickler，把 `pymatgen.*` 的类全部换成只保存状态的桩对象 `_Stub`，
pandas / numpy 照常反序列化。桩对象的 `__dict__` 就是原始 state，
元素与坐标直接从中读取（键名在 `probe_state()` 里探明）。
"""

from __future__ import annotations

import pickle

import numpy as np


class _Stub:
    """只负责攒 state 的空壳，替代任意 pymatgen 类。"""

    def __init__(self, *a, **k) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])
        else:
            self.__dict__["_state"] = state

    def __repr__(self) -> str:      # 别让日志里出现 <object at 0x..>
        keys = ",".join(sorted(self.__dict__)[:6])
        return f"<{type(self).__name__} {keys}>"


class _Elem:
    """占位「枚举成员」。

    pymatgen 的 Element 是 Enum，pickle 用 `getattr(Element, 'Y')` 还原成员。
    桩类没有这些类属性，得让元类在取任意属性时返回一个记住自己名字的对象，
    这样 `_as_symbol()` 退回 `str()` 时才拿得到 'Y' 而不是一串 repr。
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __str__(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return self._name


class _StubMeta(type):
    def __getattr__(cls, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Elem(name)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("pymatgen"):
            return _StubMeta(name, (_Stub,), {})
        return super().find_class(module, name)


def load(path: str):
    with open(path, "rb") as f:
        return _Unpickler(f).load()


# ---------------------------------------------------------------- 几何与元素

def _pick(d: dict, names: tuple[str, ...]):
    for n in names:
        if n in d:
            return d[n]
    return None


def symbols_of(mol) -> list[str]:
    """元素符号，按原子序顺。

    实测 tmQM+ 的 Molecule state 只有 `_sites`，每个 Site 的 state 是
    `{_species, coords, label, properties}`，`label` 就是元素符号。
    优先用 label；找不到再从 Composition 的 `_data` 里取（单元素组分）。
    """
    d = mol.__dict__ if not isinstance(mol, dict) else mol
    sites = _pick(d, ("_sites", "sites"))
    if sites is not None:
        out = []
        for s in sites:
            sd = getattr(s, "__dict__", {})
            lab = sd.get("label")
            if isinstance(lab, str) and lab:
                out.append(lab)
                continue
            out.append(_as_symbol(_pick(sd, ("_species", "species"))))
        return out

    sp = _pick(d, ("species", "_species", "specie", "elements"))
    if sp is None:
        raise KeyError(f"找不到 species 字段，实有：{sorted(d)}")
    return [_as_symbol(s) for s in sp]


def _as_symbol(s) -> str:
    if isinstance(s, str):
        return s
    if isinstance(s, (int, np.integer)):
        return _TABLE[int(s) - 1]
    d = getattr(s, "__dict__", None)
    if isinstance(s, dict):
        for k in ("symbol", "_symbol", "element", "label"):
            if k in d:
                v = d[k]
                return v if isinstance(v, str) else _as_symbol(v)
        # Composition 的 state 是 {_data: {Element: amount}, _natoms, ...}
        for k in ("_data", "data"):
            if k in d and isinstance(d[k], dict) and d[k]:
                first = next(iter(d[k]))
                return first if isinstance(first, str) else _as_symbol(first)
        # Species 常把元素存成 {'element': Element(...)} 或 Composition 字典
        for k in ("species", "_species"):
            if k in d:
                v = d[k]
                if isinstance(v, dict) and v:
                    return _as_symbol(next(iter(v)))
                return _as_symbol(v)
    # 最后退回 str()，pymatgen 的 Element.__str__ 就是符号本身
    t = str(s)
    return t.split()[0] if t else "?"


def coords_of(mol) -> np.ndarray:
    d = mol.__dict__ if not isinstance(mol, dict) else mol
    c = _pick(d, ("coords", "_coords", "cart_coords", "_sites", "sites"))
    if c is None:
        raise KeyError(f"找不到坐标字段，实有：{sorted(d)}")
    if isinstance(c, np.ndarray) and c.ndim == 2 and c.shape[1] == 3:
        return np.asarray(c, float)
    # sites 是 Site 列表，每个 Site 的 state 里带 coords / _coords
    arr = []
    for s in c:
        sd = getattr(s, "__dict__", {})
        v = _pick(sd, ("coords", "_coords", "cart_coords"))
        if v is None:
            raise KeyError(f"Site 里找不到坐标，实有：{sorted(sd)}")
        arr.append(np.asarray(v, float))
    return np.asarray(arr, float)


_TABLE = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
          "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
          "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
          "Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()


def probe_state(mol) -> None:
    """打印 Molecule 与首个 Site 的 state 键名，用于确认字段名。"""
    d = mol.__dict__
    print(f"Molecule state keys: {sorted(d)}")
    for k in ("sites", "_sites"):
        if k in d and len(d[k]):
            s0 = d[k][0]
            sd = getattr(s0, "__dict__", {})
            print(f"  sites[0] ({type(s0).__name__}) keys: {sorted(sd)}")
            for kk, vv in sd.items():
                print(f"    {kk} = {repr(vv)[:70]}")
            break
