"""Read-only paths to unpicklable runtime references before PoseStack caching.

Diagnostic only: this never removes or changes an object. Call immediately
before torch.save in the same process that prepared the in-memory poses.
"""
from collections import deque
import dataclasses
import types
import weakref


def find_runtime_references(root, max_nodes=300000, max_findings=80):
    import attr
    import numpy as np
    import torch
    pending = deque([("poses", root)])
    seen = set()
    findings = []
    while pending and len(seen) < max_nodes and len(findings) < max_findings:
        path, obj = pending.popleft()
        if isinstance(obj, (type(None), bool, int, float, complex, str, bytes, bytearray, np.generic)):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, (torch.Tensor, np.ndarray)):
            # Ignore numerical storage, but include any Python-side runtime
            # attributes: custom Tensor attrs can themselves contain weakrefs.
            pending.extend((path + "." + name, value)
                           for name, value in getattr(obj, "__dict__", {}).items())
            continue
        if isinstance(obj, weakref.ReferenceType):
            value = obj()
            findings.append({"path": path, "type": type(obj).__name__,
                             "referent_type": type(value).__module__ + "." + type(value).__name__})
            continue
        if type(obj).__module__ == "_thread" and type(obj).__name__ in ("lock", "RLock"):
            findings.append({"path": path, "type": type(obj).__module__ + "." + type(obj).__name__})
            continue
        if isinstance(obj, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)):
            continue
        if isinstance(obj, types.MethodType):
            pending.append((path + ".__self__", obj.__self__))
            continue
        if isinstance(obj, dict):
            for i, (key, value) in enumerate(obj.items()):
                label = repr(key)[:100] if isinstance(key, (str, int, float)) else "key" + str(i)
                pending.append((path + "[" + label + "]", value))
                pending.append((path + ".keys[" + str(i) + "]", key))
            continue
        if isinstance(obj, (list, tuple, set, frozenset, deque)):
            pending.extend((path + "[" + str(i) + "]", value) for i, value in enumerate(obj))
            continue
        attributes = dict(getattr(obj, "__dict__", {}))
        if dataclasses.is_dataclass(obj):
            attributes.update((field.name, getattr(obj, field.name)) for field in dataclasses.fields(obj))
        if attr.has(type(obj)):
            attributes.update((field.name, getattr(obj, field.name)) for field in attr.fields(type(obj)))
        for name, value in attributes.items():
            pending.append((path + "." + name, value))
    return {"read_only": True, "nodes_visited": len(seen), "pending_nodes": len(pending),
            "truncated": bool(pending), "findings": findings}
