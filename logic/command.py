"""QUndoCommand subclasses integrated with ProjectManager.

Each command delegates data mutations to ProjectManager while keeping undo/redo
state locally. Commands operate on the current image's annotation list.
"""

from typing import List, Optional, Tuple, Union

from PySide6.QtGui import QUndoCommand

from data.annotation import Annotation
from logic.manager import ProjectManager
from ai.types import PolygonResult, Point2D


def _current_annotations(manager: ProjectManager) -> Optional[List[Annotation]]:
    img = manager.get_current_image()
    return img.annotations if img else None


class AddAnnotationCommand(QUndoCommand):
    """Add a rectangle or polygon annotation to the current image."""

    def __init__(
        self,
        manager: ProjectManager,
        geometry: Union[Tuple[int, int, int, int], list],
        label: str,
        is_polygon: bool = False,
        parent=None,
    ):
        super().__init__("添加标注框", parent)
        self._manager = manager
        self._geometry = geometry
        self._label = label
        self._is_polygon = is_polygon
        self._annotation: Optional[Annotation] = None
        self._index: int = -1

    def _build_annotation(self) -> Optional[Annotation]:
        if self._is_polygon:
            points = self._geometry
            if points and isinstance(points[0], Point2D):
                poly_points = points
            else:
                poly_points = [
                    Point2D(int(p[0]), int(p[1])) for p in points
                ]
            result = PolygonResult(points=poly_points)
            return self._manager.add_polygon_annotation(result, self._label)

        x1, y1, x2, y2 = self._geometry
        return self._manager.add_annotation(
            int(x1), int(y1), int(x2), int(y2), self._label
        )

    def redo(self) -> None:
        anns = _current_annotations(self._manager)
        if anns is None:
            return
        if self._annotation is None:
            self._annotation = self._build_annotation()
        if self._annotation is None:
            return
        if self._annotation not in anns:
            anns.append(self._annotation)
            self._index = len(anns) - 1
        self._manager.is_dirty = True

    def undo(self) -> None:
        anns = _current_annotations(self._manager)
        if anns is None or self._annotation is None:
            return
        try:
            anns.remove(self._annotation)
        except ValueError:
            if 0 <= self._index < len(anns) and anns[self._index] is self._annotation:
                del anns[self._index]
        self._manager.is_dirty = True


class DeleteAnnotationCommand(QUndoCommand):
    """Remove one annotation from the current image by index."""

    def __init__(self, manager: ProjectManager, index: int, parent=None):
        super().__init__("删除标注框", parent)
        self._manager = manager
        self._index = index
        self._deleted: Optional[Annotation] = None

    def redo(self) -> None:
        img = self._manager.get_current_image()
        if img is None or not (0 <= self._index < len(img.annotations)):
            return
        if self._deleted is None:
            self._deleted = img.annotations[self._index]
        self._manager.remove_annotation(self._index)

    def undo(self) -> None:
        anns = _current_annotations(self._manager)
        if anns is None or self._deleted is None:
            return
        insert_at = min(self._index, len(anns))
        anns.insert(insert_at, self._deleted)
        self._manager.is_dirty = True


class MoveAnnotationCommand(QUndoCommand):
    """Move or resize an annotation on the current image."""

    def __init__(
        self,
        manager: ProjectManager,
        index: int,
        old_coords: Tuple[int, int, int, int],
        new_coords: Tuple[int, int, int, int],
        parent=None,
    ):
        super().__init__("移动标注框", parent)
        self._manager = manager
        self._index = index
        self._old_coords = old_coords
        self._new_coords = new_coords

    def redo(self) -> None:
        x1, y1, x2, y2 = self._new_coords
        self._manager.move_annotation(
            self._index, int(x1), int(y1), int(x2), int(y2)
        )

    def undo(self) -> None:
        x1, y1, x2, y2 = self._old_coords
        self._manager.move_annotation(
            self._index, int(x1), int(y1), int(x2), int(y2)
        )


class EditLabelCommand(QUndoCommand):
    """Change the label of an annotation on the current image."""

    def __init__(
        self,
        manager: ProjectManager,
        index: int,
        new_label: str,
        parent=None,
    ):
        super().__init__("修改标签", parent)
        self._manager = manager
        self._index = index
        self._new_label = new_label
        img = manager.get_current_image()
        if img and 0 <= index < len(img.annotations):
            self._old_label = img.annotations[index].label
        else:
            self._old_label = ""

    def redo(self) -> None:
        self._manager.update_annotation_label(self._index, self._new_label)

    def undo(self) -> None:
        self._manager.update_annotation_label(self._index, self._old_label)
