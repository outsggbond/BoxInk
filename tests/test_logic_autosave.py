"""Tests for logic.autosave.AutoSaver.

Covers:
    - force_save always calls the save callback regardless of dirty state
    - force_save resets the internal _dirty flag
    - mark_dirty sets the internal _dirty flag
    - _on_tick delegates to dirty_check callback when provided
    - _on_tick skips save when dirty_check returns False
    - _on_tick falls back to internal _dirty flag when no dirty_check
"""

from unittest.mock import MagicMock

from logic.autosave import AutoSaver


class TestAutoSaverForceSave:
    """force_save() should always invoke the callback and reset _dirty."""

    def test_force_save_calls_callback(self, qapp):
        """force_save calls save_callback even when nothing is dirty."""
        callback = MagicMock()
        saver = AutoSaver(save_callback=callback)

        saver.force_save()

        callback.assert_called_once()

    def test_force_save_resets_dirty(self, qapp):
        """After force_save, the internal _dirty flag must be False."""
        callback = MagicMock()
        saver = AutoSaver(save_callback=callback)
        saver.mark_dirty()
        assert saver._dirty is True

        saver.force_save()

        assert saver._dirty is False


class TestAutoSaverMarkDirty:
    """mark_dirty() sets the internal dirty flag."""

    def test_mark_dirty_sets_flag(self, qapp):
        """Calling mark_dirty toggles _dirty to True."""
        callback = MagicMock()
        saver = AutoSaver(save_callback=callback)
        assert saver._dirty is False

        saver.mark_dirty()

        assert saver._dirty is True


class TestAutoSaverOnTick:
    """_on_tick() decides whether to save based on dirty state."""

    def test_on_tick_with_dirty_check(self, qapp):
        """When dirty_check returns True, save_callback is called and
        _dirty is reset to False."""
        callback = MagicMock()
        dirty_check = MagicMock(return_value=True)
        saver = AutoSaver(save_callback=callback, dirty_check=dirty_check)

        saver._on_tick()

        dirty_check.assert_called_once()
        callback.assert_called_once()
        assert saver._dirty is False

    def test_on_tick_when_not_dirty(self, qapp):
        """When dirty_check returns False, save_callback is NOT called."""
        callback = MagicMock()
        dirty_check = MagicMock(return_value=False)
        saver = AutoSaver(save_callback=callback, dirty_check=dirty_check)

        saver._on_tick()

        dirty_check.assert_called_once()
        callback.assert_not_called()

    def test_on_tick_without_dirty_check(self, qapp):
        """Without an external dirty_check, _on_tick uses the internal
        _dirty flag: saves when True, skips when False."""
        callback = MagicMock()
        saver = AutoSaver(save_callback=callback)
        # No dirty_check provided; _dirty starts as False
        saver._on_tick()
        callback.assert_not_called()

        # Now mark dirty and tick again
        saver.mark_dirty()
        saver._on_tick()
        callback.assert_called_once()
        assert saver._dirty is False


class TestAutoSaverOnTickException:
    """_on_tick() should catch and suppress exceptions from save_callback."""

    def test_on_tick_catches_callback_exception(self, qapp):
        """An exception inside save_callback must not propagate."""
        callback = MagicMock(side_effect=RuntimeError("disk full"))
        dirty_check = MagicMock(return_value=True)
        saver = AutoSaver(save_callback=callback, dirty_check=dirty_check)

        # Should not raise
        saver._on_tick()

        callback.assert_called_once()
        # _dirty is still reset even after an exception
        assert saver._dirty is False
