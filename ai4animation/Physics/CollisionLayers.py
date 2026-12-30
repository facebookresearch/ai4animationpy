# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Runtime collision-layer registration and query-mask resolution."""


class CollisionLayers:
    _Layers = {}

    @classmethod
    def Register(cls, name=None):
        if name is None:
            return None
        if not isinstance(name, str) or not name:
            raise ValueError("Collision layer names must be nonempty strings.")
        if name not in cls._Layers:
            cls._Layers[name] = 1 << len(cls._Layers)
        return cls._Layers[name]

    @classmethod
    def Mask(cls, layers):
        """Resolve a mask; unregistered layer names contribute no matches."""
        if layers is None:
            return None
        if isinstance(layers, int):
            if layers < 0:
                raise ValueError("Collision layer masks must be nonnegative.")
            return layers
        if isinstance(layers, str):
            layers = (layers,)
        try:
            names = tuple(layers)
        except TypeError as error:
            raise ValueError(
                "Collision layers must be a name, iterable of names, or integer mask."
            ) from error

        mask = 0
        for name in names:
            if name not in cls._Layers:
                continue
            mask |= cls._Layers[name]
        return mask

    @classmethod
    def Matches(cls, layer, mask):
        return mask is None or (layer is not None and bool(layer & mask))
