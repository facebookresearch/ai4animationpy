# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Abstract base class for entity components in the ECS architecture."""

from abc import ABC


class Component(ABC):
    """Base component attached to an Entity in the scene graph."""

    Entity = None
    Enabled = True

    def Start(self) -> None:
        """Called once when the component is first attached to an entity."""

    def Standalone(self) -> None:
        """Called when the application is running in standalone (windowed) mode."""

    def Update(self) -> None:
        """Called every frame to update component state."""

    def Draw(self) -> None:
        """Called every frame to render component visuals."""

    def GUI(self) -> None:
        """Called every frame to render component GUI elements."""

    def Destroy(self) -> None:
        """Called before the component's entity is removed from the scene."""
