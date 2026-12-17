"""Key grammar of :mod:`pdeobs.bench`: every registry entry is addressed as ``namespace:label``.

* Both parts are normalised with :func:`pdeobs.registry.normalize_name` (case-insensitive; ``v2:U256`` -> ``v2:u256``).
* A bare label is accepted only when exactly one namespace holds it. A label held by two or more namespaces, or a label
  listed in :data:`CONFUSABLE`, raises :class:`AmbiguousKey` with the qualified candidates. This is the guard against the
  known identity traps of the campaign: old MXR3 vs MXR3_K256, the REAL MXR2 vs the RPB MXR2_K256, the October vs the
  November P4n cohort, and the RPB grid label (the dataset id says ref128, the stored grid is 64^2).
* Aliases are explicit and one-directional (:data:`ALIASES`). Resolving an alias emits an :class:`AliasNotice` warning
  naming both keys, so the substitution is visible in logs (the P2-2 audit: run ids carry the token ``senseiver`` while
  the method is ``senseiver_v2``).
"""
from __future__ import annotations

import warnings
from typing import Generic, Iterable, Iterator, Mapping, TypeVar

from ..registry import normalize_name

T = TypeVar("T")


class BenchKeyError(LookupError):
    """Unknown or malformed ``namespace:label`` key."""


class AmbiguousKey(BenchKeyError):
    """A bare label that more than one namespace holds (or a known confusable label): qualify it."""


class AliasNotice(UserWarning):
    """An explicit one-directional alias was resolved; the message names the alias and its target."""


# Bare labels that are refused even when only one registry currently holds them: each names a known identity trap.
CONFUSABLE: Mapping[str, tuple[str, ...]] = {
    "mxr3": ("mix:old_mxr3", "mix:mxr3_k256", "mix:ks_mxr3"),
    "mxr2": ("mix:piv_mxr2", "mix:mxr2_k256"),
    "mxc2": ("mix:old_mxc2",),
    "p4n": ("cohort:oct_v4", "cohort:repair_nov"),
    "rpb": ("rpb:poisson_rpb_ref128",),
    "senseiver": ("method:senseiver_v2",),
    "u256": ("v2:u256", "piv:u256"),
    "c256": ("v2:c256", "piv:c256"),
    "g256": ("v2:g256", "piv:g256"),
}

# One-directional aliases: alias key -> target key. Printed (warned) whenever used.
ALIASES: Mapping[str, str] = {
    "method:senseiver": "method:senseiver_v2",
}


def split_key(key: str) -> tuple[str | None, str]:
    """(namespace or None, label), both normalised. ``"v2:U256"`` -> ``("v2", "u256")``; ``"U256"`` -> ``(None, "u256")``."""
    if not isinstance(key, str) or not key.strip():
        raise BenchKeyError("a key must be a non-empty string 'namespace:label'")
    text = key.strip()
    if text.count(":") > 1:
        raise BenchKeyError(f"{key!r}: a key has one namespace separator, 'namespace:label'")
    if ":" in text:
        ns, label = text.split(":", 1)
        if not ns.strip() or not label.strip():
            raise BenchKeyError(f"{key!r}: both namespace and label are required")
        return normalize_name(ns), normalize_name(label)
    return None, normalize_name(text)


def canonical(key: str) -> str:
    """Normalised ``namespace:label``; a bare label is returned without a namespace (it must be resolved)."""
    ns, label = split_key(key)
    return label if ns is None else f"{ns}:{label}"


class KeyedRegistry(Generic[T]):
    """Entries addressed by ``namespace:label``. Bare labels resolve only when unambiguous; aliases are explicit."""

    def __init__(self, name: str) -> None:
        self.name = normalize_name(name)
        self._items: dict[str, T] = {}

    def add(self, key: str, obj: T, *, replace: bool = False) -> T:
        ns, label = split_key(key)
        if ns is None:
            raise BenchKeyError(f"{key!r}: registry entries need a namespace ('namespace:label')")
        full = f"{ns}:{label}"
        if full in self._items and not replace:
            raise BenchKeyError(f"{full!r} is already registered in {self.name}")
        self._items[full] = obj
        return obj

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

    def items(self) -> tuple[tuple[str, T], ...]:
        return tuple((k, self._items[k]) for k in self.keys())

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self.resolve(key, warn=False)
        except BenchKeyError:
            return False
        return True

    def candidates(self, label: str) -> tuple[str, ...]:
        lab = normalize_name(label)
        return tuple(k for k in self.keys() if k.split(":", 1)[1] == lab)

    def resolve(self, key: str, *, warn: bool = True) -> str:
        """The full registered key of ``key``; raises :class:`AmbiguousKey` / :class:`BenchKeyError`."""
        ns, label = split_key(key)
        if ns is not None:
            full = f"{ns}:{label}"
            if full in ALIASES and ALIASES[full] in self._items:
                target = ALIASES[full]
                if warn:
                    warnings.warn(f"alias {full!r} resolved to {target!r} (one-directional alias)", AliasNotice, stacklevel=3)
                full = target
            if full not in self._items:
                near = ", ".join(self.candidates(label)) or "none"
                raise BenchKeyError(f"unknown {self.name} key {full!r} (same label in other namespaces: {near})")
            return full
        if label in CONFUSABLE:
            raise AmbiguousKey(f"{key!r} is a known confusable label; use one of {', '.join(CONFUSABLE[label])}")
        found = self.candidates(label)
        if len(found) == 1:
            return found[0]
        if not found:
            raise BenchKeyError(f"unknown {self.name} label {key!r}; keys are 'namespace:label' (see `python -m pdeobs.bench list`)")
        raise AmbiguousKey(f"{key!r} is held by several namespaces: {', '.join(found)}; qualify it")

    def get(self, key: str) -> T:
        return self._items[self.resolve(key)]


def check_unique(keys: Iterable[str]) -> None:
    """Raise when two keys normalise to the same ``namespace:label``."""
    seen: dict[str, str] = {}
    for k in keys:
        c = canonical(k)
        if c in seen:
            raise BenchKeyError(f"{k!r} and {seen[c]!r} normalise to the same key {c!r}")
        seen[c] = k


__all__ = ["ALIASES", "AliasNotice", "AmbiguousKey", "BenchKeyError", "CONFUSABLE", "KeyedRegistry", "canonical", "check_unique",
           "split_key"]
