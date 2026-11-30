import logging

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
    QTransform,
)
from PySide6.QtWidgets import QWidget

from app.core.quality import color_scale, displacement, max_displacement
from app.gui.overlay_render import (
    DIVERGING,
    NO_VALUE_RGB,
    RAMP,
    LineLayer,
    arrow_polylines,
    diverging_bins,
    ramp_bins,
    to_screen,
)
from app.models.project_state import STRAIN_COLOR_MODES, ProjectState

logger = logging.getLogger(__name__)

KEPT_RGB = (0, 220, 0)  # tracked markers (and cleanup-preview keeps)
DROP_RGB = (255, 60, 60)  # cleanup-preview drops
TRAIL_OPACITY = 0.55  # trails recede behind the markers
TRAIL_VERTICES = 96  # a full trajectory is drawn through at most this many frames
STRAIN_MAP_OPACITY = 0.6  # the filled strain map lets the specimen show through
STRAIN_SCALE_FRAMES = 16  # frames sampled over the range for the fixed strain color scale
STRAIN_FRAME_CACHE = 32  # frames whose strain is kept (stepping back and forth, playback)
# A mesh triangle with a longer edge than this many window radii spans a gap in the points
# (a hole, a concave outline) and is not filled.
STRAIN_MAP_MAX_EDGE = 1.2
COLOR_TITLES = {
    "fb_error": "FB error (mean, px)",
    "displacement": "Displacement from reference (px)",
    "exx": "Strain Exx (Green\u2013Lagrange)",
    "eyy": "Strain Eyy (Green\u2013Lagrange)",
    "exy": "Shear strain Exy (Green\u2013Lagrange)",
    "e1": "Major principal strain e1 (\u03bb1 \u2212 1)",
    "e2": "Minor principal strain e2 (\u03bb2 \u2212 1)",
}
EMPTY_HINT = ("Open a folder of images (Ctrl+O) or a project (Ctrl+Shift+O),\n"
              "or drop a folder, images or a project file here.")


def _trail_frames(cut: int) -> np.ndarray:
    """Cut frames a full trajectory up to ``cut`` is drawn through (evenly thinned, both ends
    kept), so a long sequence costs the same as a short one."""
    if cut + 1 <= TRAIL_VERTICES:
        return np.arange(cut + 1)
    return np.unique(np.round(np.linspace(0, cut, TRAIL_VERTICES)).astype(int))


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    """Convert a 3-channel BGR uint8 array to an independent (copied) QImage."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return image.copy()  # detach from the numpy buffer


class CanvasView(QWidget):
    """Displays the current frame with image-space overlays.

    All overlay geometry is kept in image coordinates; the image->widget QTransform is the
    single place where image space is mapped to screen space (rebuilt on every paint so it
    tracks widget resizing).
    """

    imageClicked = Signal(QPointF)  # emitted with image-space coordinates on left click

    def __init__(self, state: ProjectState, parent=None):
        super().__init__(parent)
        self._state = state
        self._qimage: QImage = QImage()
        self._img_w = 0
        self._img_h = 0
        self._transform = QTransform()
        self._preview_keep_mask = None  # set by cleanup preview: bool (P,) over active points
        self._frame_source = None  # frames shown instead of the state's (a preview), see below
        self._scale_cache = (None, {})  # ((id(result), revision), {color mode: scale})
        self._strain_cache = None  # strain windows of the result + active set + radius
        self._empty_hint = EMPTY_HINT  # shown without an image
        # Plugin extension points (see app/plugins/api.py). Overlays are callables
        # fn(painter, canvas) drawn in screen space after the built-in overlays; the optional
        # interaction handler receives image-space mouse events while installed.
        self._overlays: list = []
        self._interaction = None
        self._zoom = 1.0  # user zoom on top of the fit scale
        self._pan = QPointF(0.0, 0.0)  # screen-space pan offset
        self._panning = False
        self._last_pan_pos = QPointF(0.0, 0.0)
        self._pan_tool = False  # hand-tool mode (toolbar toggle): left-drag pans
        self._space_pan = False  # Spacebar held: temporary left-drag pan
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def set_empty_hint(self, text: str) -> None:
        """The text shown while no image is loaded."""
        if text != self._empty_hint:
            self._empty_hint = text
            self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    # ---- navigation -----------------------------------------------------
    def _zoom_at(self, factor: float, center: QPointF) -> None:
        """Scale by `factor` while keeping the image point under `center` fixed on screen."""
        before = self.screen_to_image(center)
        self._zoom = max(0.1, min(self._zoom * factor, 50.0))
        self._transform = self._build_transform()
        after = self._transform.map(before)
        self._pan += center - after
        self.update()

    def zoom_in(self) -> None:
        self._zoom_at(1.25, QPointF(self.rect().center()))

    def zoom_out(self) -> None:
        self._zoom_at(0.8, QPointF(self.rect().center()))

    def set_pan_tool(self, enabled: bool) -> None:
        """Toggle the hand tool: while on, a left-drag pans instead of placing points."""
        self._pan_tool = enabled
        self._apply_nav_cursor()

    def _apply_nav_cursor(self) -> None:
        """Reflect the current navigation mode in the cursor (open hand when pannable)."""
        if self._panning:
            return  # mid-drag: keep the closed-hand cursor set by the press handler
        if self._pan_tool or self._space_pan:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def set_preview_mask(self, mask) -> None:
        """Set a per-point keep mask for the cleanup preview (None clears it)."""
        self._preview_keep_mask = mask
        self.update()

    # ---- plugin extension points ---------------------------------------
    def add_overlay(self, fn) -> None:
        """Register a custom overlay painter ``fn(painter, canvas)`` (drawn in screen space,
        after the built-in overlays). Idempotent. Call ``update()`` / ``request_redraw`` to show."""
        if fn not in self._overlays:
            self._overlays.append(fn)
            self.update()

    def remove_overlay(self, fn) -> None:
        """Unregister a previously added overlay painter (no-op if not registered)."""
        if fn in self._overlays:
            self._overlays.remove(fn)
            self.update()

    def set_interaction(self, handler) -> None:
        """Install a mouse-interaction handler. While set, left-button press/move/release are
        delivered to it (in image coordinates) instead of the default ROI click. Replacing an
        existing handler calls its ``on_cancel`` first."""
        if self._interaction is handler:
            return
        self.clear_interaction()
        self._interaction = handler

    def clear_interaction(self) -> None:
        """Remove the active interaction handler, calling its ``on_cancel`` if present."""
        handler, self._interaction = self._interaction, None
        if handler is not None:
            cancel = getattr(handler, "on_cancel", None)
            if cancel is not None:
                try:
                    cancel()
                except Exception:  # a broken handler must not wedge the canvas
                    logger.exception("Canvas interaction cancellation failed")

    def _dispatch_interaction(self, name: str, event) -> bool:
        """Send an image-space mouse event to the active interaction handler. Returns True if a
        handler consumed it. Exceptions are swallowed so a buggy plugin can't crash the canvas."""
        handler = self._interaction
        if handler is None:
            return False
        method = getattr(handler, name, None)
        if method is None:
            return True  # handler is active but doesn't care about this event
        try:
            method(self.screen_to_image(event.position()), event)
        except Exception:
            logger.exception("Canvas interaction handler %s failed", name)
        return True

    def _right_press_consumed(self, event) -> bool:
        """Give the active interaction a chance to handle a right-click (e.g. N-Gon close).

        Unlike ``_dispatch_interaction``, this returns False when the handler lacks
        ``on_right_press`` so right-drag still pans for tools/plugins that don't opt in. Do not
        fold this back into ``_dispatch_interaction`` — the missing-method default is opposite.
        """
        handler = self._interaction
        if handler is None:
            return False
        method = getattr(handler, "on_right_press", None)
        if method is None:
            return False
        try:
            method(self.screen_to_image(event.position()), event)
        except Exception:
            logger.exception("Canvas right-click interaction failed")
        return True

    def set_frame_source(self, source) -> None:
        """Show the frames of ``source`` (anything with ``load_bgr(index)``, e.g. the
        :class:`~app.core.normalization.NormalizedFrames` a dialog is trying out) instead of the
        state's; ``None`` returns to the state's frames. The state itself is not involved."""
        if source is not self._frame_source:
            previous, self._frame_source = self._frame_source, source
            try:
                self.refresh()
            except Exception:
                self._frame_source = previous
                raise

    def refresh(self) -> None:
        """Rebuild the cached frame image from the current state and repaint. The image is the
        state's ``frames``: the sequence, seen through the intensity normalization if one is
        set (or the preview source of :meth:`set_frame_source`)."""
        seq = self._state.sequence
        if seq is None:
            self._qimage = QImage()
            self._img_w = self._img_h = 0
        else:
            source = self._frame_source
            if source is None or getattr(source, "sequence", source) is not seq:
                source = self._state.frames  # no preview, or one of a sequence that is gone
            bgr = source.load_bgr(self._state.current_index)
            self._img_h, self._img_w = bgr.shape[:2]
            self._qimage = bgr_to_qimage(bgr)
        self.update()

    # ---- coordinate mapping --------------------------------------------
    def _fit_transform(self) -> QTransform:
        scale = min(self.width() / self._img_w, self.height() / self._img_h)
        offset_x = (self.width() - self._img_w * scale) / 2.0
        offset_y = (self.height() - self._img_h * scale) / 2.0
        transform = QTransform()
        transform.translate(offset_x, offset_y)
        transform.scale(scale, scale)
        return transform

    def _build_transform(self) -> QTransform:
        """image -> screen = fit (aspect-preserving) then user zoom/pan (in screen space)."""
        if self._img_w == 0 or self._img_h == 0:
            return QTransform()
        view = QTransform()
        view.translate(self._pan.x(), self._pan.y())
        view.scale(self._zoom, self._zoom)
        return self._fit_transform() * view

    def image_to_screen(self, x: float, y: float) -> QPointF:
        return self._transform.map(QPointF(x, y))

    def screen_to_image(self, point: QPointF) -> QPointF:
        inverted, ok = self._transform.inverted()
        return inverted.map(point) if ok else QPointF(point)

    # ---- input ----------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if self._qimage.isNull():
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._pan_tool or self._space_pan:
                self._panning = True
                self._last_pan_pos = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            elif not self._dispatch_interaction("on_press", event):
                self.imageClicked.emit(self.screen_to_image(event.position()))
        elif event.button() == Qt.MouseButton.RightButton and self._right_press_consumed(event):
            pass  # consumed by the active interaction (e.g. N-Gon close)
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._panning = True
            self._last_pan_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            pos = event.position()
            self._pan += pos - self._last_pan_pos
            self._last_pan_pos = pos
            self.update()
        elif not self._qimage.isNull():
            self._dispatch_interaction("on_move", event)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            self._panning = False
            self._apply_nav_cursor()
        elif event.button() == Qt.MouseButton.LeftButton:
            self._dispatch_interaction("on_release", event)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.reset_view()
        if self._interaction is not None:
            # Qt's default handler delivers the second click of a double-click as another press:
            # the active tool would act twice at one spot (a duplicate seed, a deleted neighbour).
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        if self._qimage.isNull():
            return
        pixel = event.pixelDelta()
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)  # Cmd on macOS
        # Zoom for a mouse wheel (no pixelDelta) or when Cmd/Ctrl is held; a bare two-finger
        # trackpad scroll (pixelDelta present, no modifier) pans like a native image viewer.
        if pixel.isNull() or ctrl:
            delta = event.angleDelta().y() or pixel.y()
            if delta == 0:
                return
            self._zoom_at(1.25 if delta > 0 else 0.8, event.position())
        else:
            self._pan += QPointF(pixel)
            self.update()

    def event(self, e):
        # macOS sends pinch as a native gesture, not a wheel event.
        if e.type() == QEvent.Type.NativeGesture and e.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            if not self._qimage.isNull():
                self._zoom_at(1.0 + e.value(), e.position())
            return True
        return super().event(e)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pan = True
            self._apply_nav_cursor()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pan = False
            self._apply_nav_cursor()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        # The matching key-release never arrives once focus moves elsewhere (a dialog, another
        # window, Alt+Tab), which would leave Space-pan latched until Space is pressed again.
        self._space_pan = False
        self._panning = False
        self._apply_nav_cursor()
        super().focusOutEvent(event)

    # ---- painting -------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        if self._qimage.isNull():
            painter.setPen(QColor(150, 154, 160))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty_hint)
            return
        self._transform = self._build_transform()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setTransform(self._transform)
        painter.drawImage(0, 0, self._qimage)

        # Overlays are drawn in screen space (after resetting the transform) so pen widths
        # and marker sizes stay constant regardless of image scale.
        painter.resetTransform()
        self._draw_roi(painter)
        self._draw_features(painter)
        self._draw_tracked(painter)
        self._draw_overlays(painter)

    def _draw_overlays(self, painter: QPainter) -> None:
        """Paint each registered plugin overlay in screen space. A failing overlay is removed so
        one buggy plugin can't break every subsequent paint."""
        for fn in list(self._overlays):
            painter.save()
            try:
                fn(painter, self)
            except Exception:
                logger.exception("Canvas overlay failed and was removed")
                self._overlays.remove(fn)
            finally:
                painter.restore()

    def _draw_roi(self, painter: QPainter) -> None:
        """Draw the ROI, only on the reference frame: it is defined in the reference
        configuration and does not follow the deformation, so on other frames it would
        only cover the image. "Show ROI" off hides it only once there are points: while
        the ROI is being drawn or no seeds exist yet it is always shown."""
        if not self._state.display_params["show_roi"] and self._has_points():
            return
        if not self._state.on_reference_frame:
            return
        roi = self._state.roi
        if roi is None or not roi.corners:
            return
        screen_pts = [self.image_to_screen(x, y) for x, y in roi.corners]

        painter.setPen(QPen(QColor(255, 215, 0), 2))
        if roi.is_complete:
            painter.setBrush(QBrush(QColor(255, 215, 0, 40)))
            painter.drawPolygon(QPolygonF(screen_pts))
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if len(screen_pts) >= 2:
                painter.drawPolyline(QPolygonF(screen_pts))

        # Vertex handles only for low-vertex shapes; a circle (64-gon) reads as its outline.
        if len(screen_pts) <= 16:
            painter.setBrush(QBrush(QColor(255, 0, 255)))
            painter.setPen(QPen(QColor(255, 0, 255), 1))
            for pt in screen_pts:
                painter.drawEllipse(pt, 4, 4)

    def _has_points(self) -> bool:
        """Whether seed points (detected or defined) or a tracking result exist."""
        feats = self._state.features
        return (feats is not None and len(feats) > 0) or self._state.result is not None

    def _draw_features(self, painter: QPainter) -> None:
        """Draw the raw reference-frame seed points (only before tracking exists)."""
        feats = self._state.features
        if feats is None or len(feats) == 0 or self._state.result is not None:
            return
        if self._state.current_index != self._state.reference_index:
            return
        display = self._state.display_params
        if not display["show_markers"]:
            return
        radius = display["marker_size"]
        cyan = QColor(0, 255, 255)
        cyan.setAlpha(round(255 * display["marker_opacity"] / 100))
        painter.setPen(QPen(cyan, 1))
        painter.setBrush(QBrush(cyan))
        for x, y in feats:
            painter.drawEllipse(self.image_to_screen(x, y), radius, radius)

    def _color_values(self, mode: str, cut: int):
        """``(per-point values, color scale)`` for a "color by" display mode. The scale is fixed
        for the whole range (computed once per result and active set), so colors do not shift
        while stepping through frames."""
        state = self._state
        result = state.result
        # The revision advances whenever the result or the active set changes, so (id, revision)
        # identifies them without keeping a discarded result alive.
        key = (id(result), state.revision)
        if self._scale_cache[0] != key:
            self._scale_cache = (key, {})
        scales = self._scale_cache[1]
        if mode in STRAIN_COLOR_MODES:
            return self._strain_values(mode, cut)
        active = state.active_mask if state.active_mask is not None else slice(None)
        if mode == "fb_error":
            values = result.fb_mean_error
            if mode not in scales:
                scales[mode] = color_scale(values[active])
        else:  # displacement from the reference position
            values = displacement(result, cut)
            if mode not in scales:
                scales[mode] = color_scale(max_displacement(result)[active])
        return values, scales[mode]

    # ---- local strain ----------------------------------------------------------------------
    def _strain_windows(self) -> dict:
        """The strain windows (app.core.strain) of the active points for the display's
        ``strain_radius``, with what is derived from them: per-frame deformation gradients, the
        color scale of each strain mode and the triangle mesh of the filled map. Rebuilt when
        the result, the active set or the radius changes."""
        state = self._state
        result = state.result
        radius = state.display_params["strain_radius"]
        key = (id(result), state.revision, radius)
        cache = self._strain_cache
        if cache is None or cache["key"] != key:
            from app.core.strain import StrainWindow  # deferred: needs scipy

            ids = (np.flatnonzero(state.active_mask) if state.active_mask is not None
                   else np.arange(result.n_points))
            try:
                window = StrainWindow(result.coords_fw[0, ids], radius or None)
            except ValueError:  # fewer than two points, or all at one place: no strain anywhere
                window = None
            cache = self._strain_cache = dict(key=key, ids=ids, window=window, frames={},
                                              scales={}, triangles=None)
        return cache

    def _strain_gradients(self, cache: dict, cuts) -> np.ndarray:
        """Deformation gradients of the active points at cut frame(s) ``cuts``."""
        result = self._state.result
        ids = cache["ids"]
        gradients, _ = cache["window"].deformation_gradients(
            result.coords_fw[cuts][..., ids, :], result.status_fw[cuts][..., ids].astype(bool))
        return gradients

    def _strain_values(self, mode: str, cut: int):
        """``(per-point values, scale)`` of strain mode ``mode`` at ``cut``: NaN where a point
        has no strain; the color scale runs from ``-scale`` to ``+scale``."""
        from app.core.strain import component

        result = self._state.result
        cache = self._strain_windows()
        values = np.full(result.n_points, np.nan)
        if cache["window"] is None:
            return values, 1.0
        frames = cache["frames"]
        if cut not in frames:
            if len(frames) >= STRAIN_FRAME_CACHE:
                frames.clear()
            frames[cut] = self._strain_gradients(cache, cut)
        values[cache["ids"]] = component(frames[cut], mode)
        scales = cache["scales"]
        if mode not in scales:
            # Fixed for the whole range, from frames spread over it (every frame of a long
            # sequence would take too long for a first paint).
            n = result.n_frames
            sample = np.unique(np.round(np.linspace(0, n - 1, min(n, STRAIN_SCALE_FRAMES))).astype(int))
            scales[mode] = color_scale(np.abs(component(self._strain_gradients(cache, sample), mode)))
        return values, scales[mode]

    def _strain_triangles(self, cache: dict) -> np.ndarray:
        """``(m, 3)`` point indices of the triangle mesh the filled strain map is drawn on: the
        Delaunay triangulation of the active points' reference positions, without triangles
        that span a gap."""
        if cache["triangles"] is None:
            from scipy.spatial import Delaunay, QhullError

            ids, window = cache["ids"], cache["window"]
            triangles = np.zeros((0, 3), dtype=np.intp)
            if window is not None and len(ids) >= 3:
                reference = window.reference
                try:
                    simplices = Delaunay(reference).simplices
                except (QhullError, ValueError):  # e.g. all points on one line
                    simplices = triangles
                corners = reference[simplices]
                edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
                simplices = simplices[edges.max(axis=1) <= STRAIN_MAP_MAX_EDGE * window.radius]
                triangles = ids[simplices]
            cache["triangles"] = triangles
        return cache["triangles"]

    def _draw_strain_map(self, painter: QPainter, mode: str, cut: int) -> None:
        """Fill the mesh triangles whose three points have a strain at ``cut`` with the color
        of their mean value, at the points' current positions."""
        values, scale = self._strain_values(mode, cut)
        triangles = self._strain_triangles(self._strain_windows())
        corner_values = values[triangles]
        defined = np.isfinite(corner_values).all(axis=1)
        if not defined.any():
            return
        triangles = triangles[defined]
        bins = diverging_bins(corner_values[defined].mean(axis=1), scale)
        screen = to_screen(self._transform, self._state.result.coords_fw[cut][triangles])
        layer = LineLayer(self.width(), self.height(), self.devicePixelRatioF())
        for b in np.unique(bins):
            layer.polygons(screen[bins == b], DIVERGING[b])
        self._draw_layer(painter, layer, STRAIN_MAP_OPACITY)

    def _point_groups(self, points: np.ndarray, cut: int):
        """Split the drawn ``points`` into ``(rgb, point indices, ramp?)`` color groups: the
        cleanup preview's kept/dropped, one uniform color, or bins of the color ramp."""
        preview = self._preview_keep_mask
        if preview is not None:
            keep = np.asarray(preview, dtype=bool)[points]
            return [(KEPT_RGB, points[keep], False), (DROP_RGB, points[~keep], False)]
        mode = self._state.display_params["color_by"]
        if mode == "uniform":
            return [(KEPT_RGB, points, False)]
        values, scale = self._color_values(mode, cut)
        if mode in STRAIN_COLOR_MODES:
            bins = diverging_bins(values[points], scale)
            return [(DIVERGING[b] if b >= 0 else NO_VALUE_RGB, points[bins == b], True)
                    for b in np.unique(bins)]
        bins = ramp_bins(values[points], scale)
        return [(RAMP[b], points[bins == b], True) for b in np.unique(bins)]

    def _draw_layer(self, painter: QPainter, layer: LineLayer, opacity: float) -> None:
        image = layer.image()
        if image is not None:
            painter.save()
            painter.setOpacity(opacity)
            painter.drawImage(QPointF(0, 0), image)
            painter.restore()

    def _draw_tracked(self, painter: QPainter) -> None:
        """Draw the current frame's tracked points: optional motion trails and displacement
        arrows, then the markers. Markers are green, or colored by a per-point quantity (Display
        dialog); during a cleanup preview kept points are green and points to drop red. A point
        that was found again on this frame after it had been lost (see app.core.recovery) is a
        ring instead of a dot. Removed points and points without a valid position on this frame
        are not drawn. With a strain color mode the area between the points can be filled too
        (also while the markers are hidden)."""
        state = self._state
        result = state.result
        if result is None or not state.current_in_range:
            return
        display = state.display_params
        cut = state.global_to_cut(state.current_index)
        mode = display["color_by"]
        strain_map = (display["strain_map"] and mode in STRAIN_COLOR_MODES
                      and self._preview_keep_mask is None)
        if strain_map:
            self._draw_strain_map(painter, mode, cut)
        if not display["show_markers"]:
            if strain_map:
                self._draw_color_legend(painter, mode, cut)
            return
        radius = display["marker_size"]
        opacity = display["marker_opacity"] / 100
        coords = result.coords_fw
        visible = result.status_fw[cut].astype(bool)
        if state.active_mask is not None:
            visible &= state.active_mask
        groups = self._point_groups(np.flatnonzero(visible), cut)
        transform = self._transform

        # Without recovery validity is cumulative: a point valid now was valid at every earlier
        # frame. A recovered point may have been invalid before; its position is frozen there,
        # so a full trail runs straight across the gap, and the step from the previous frame is
        # only drawn where that frame is valid too.
        trail = display["trail"]
        if trail != "none" and cut > 0:
            frames = [cut - 1, cut] if trail == "previous" else _trail_frames(cut)
            before = result.status_fw[cut - 1].astype(bool)
            layer = LineLayer(self.width(), self.height(), self.devicePixelRatioF())
            for rgb, points, _ in groups:
                if trail == "previous":
                    points = points[before[points]]
                if points.size:
                    path = coords[frames][:, points].transpose(1, 0, 2)  # (points, frames, 2)
                    layer.polylines(to_screen(transform, path), rgb)
            self._draw_layer(painter, layer, opacity * TRAIL_OPACITY)
        if display["show_vectors"] and cut > 0:
            layer = LineLayer(self.width(), self.height(), self.devicePixelRatioF())
            for rgb, points, _ in groups:
                if points.size:
                    start = coords[0, points]
                    tip = start + (coords[cut, points] - start) * display["vector_scale"]
                    shafts, heads = arrow_polylines(to_screen(transform, start), to_screen(transform, tip))
                    layer.polylines(shafts, rgb)
                    layer.polylines(heads, rgb)
            self._draw_layer(painter, layer, opacity)

        alpha = round(255 * opacity)
        if display["show_window_box"]:
            # Use the win_size tracking actually used (recorded on the result), not the live
            # param, which the user may have edited after tracking without re-running. Legacy LK
            # results without one fall back to the live LK window; other algorithms may have none.
            fallback = state.lk_params["win_size"] if result.tracking_method == "lk" else 0
            half = (result.win_size or fallback) / 2.0
            if half > 0:
                box_color = QColor(*KEPT_RGB)
                box_color.setAlpha(alpha)
                painter.setPen(QPen(box_color, 1))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for x, y in coords[cut, visible]:
                    # The window box is an image-space region, so map its corners through the
                    # transform: it scales with zoom (unlike the constant-size markers).
                    painter.drawRect(QRectF(self.image_to_screen(x - half, y - half),
                                            self.image_to_screen(x + half, y + half)))

        ring = QColor(255, 255, 255, round(210 * opacity))
        found_again = result.recovered_fw[cut]
        for rgb, points, on_ramp in groups:
            if not points.size:
                continue
            color = QColor(*rgb)
            color.setAlpha(alpha)
            tracked, recovered = points[~found_again[points]], points[found_again[points]]
            # A light ring keeps ramp colors legible on dark image regions.
            painter.setPen(QPen(ring if on_ramp else color, 1))
            painter.setBrush(QBrush(color))
            for x, y in to_screen(transform, coords[cut, tracked]):
                painter.drawEllipse(QPointF(float(x), float(y)), radius, radius)
            if recovered.size:
                # Found again on this frame: a ring in the point's color, not a filled dot.
                painter.setPen(QPen(color, 1.6))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for x, y in to_screen(transform, coords[cut, recovered]):
                    painter.drawEllipse(QPointF(float(x), float(y)), radius + 0.5, radius + 0.5)
        if self._preview_keep_mask is None and display["color_by"] != "uniform":
            self._draw_color_legend(painter, display["color_by"], cut)

    def _draw_color_legend(self, painter: QPainter, mode: str, cut: int) -> None:
        """A color-scale key in the lower-left corner for the "color by" display modes."""
        _, scale = self._color_values(mode, cut)
        title = COLOR_TITLES[mode]
        signed = mode in STRAIN_COLOR_MODES  # a diverging scale around zero
        colors = DIVERGING if signed else RAMP
        font = QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        bar_w, bar_h, pad = 160, 9, 8
        width = max(bar_w, metrics.horizontalAdvance(title)) + 2 * pad
        height = pad + metrics.height() + 4 + bar_h + 2 + metrics.height() + pad - 2
        box = QRectF(10, self.height() - height - 10, width, height)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 26, 190))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QColor(240, 239, 236))
        top = box.top() + pad
        painter.drawText(QRectF(box.left() + pad, top, width - 2 * pad, metrics.height()),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        bar = QRectF(box.left() + pad, top + metrics.height() + 4, bar_w, bar_h)
        gradient = QLinearGradient(bar.topLeft(), bar.topRight())
        for i, rgb in enumerate(colors):
            gradient.setColorAt(i / (len(colors) - 1), QColor(*rgb))
        painter.setBrush(gradient)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(bar)
        labels = QRectF(bar.left(), bar.bottom() + 2, bar_w, metrics.height())
        painter.setPen(QColor(200, 200, 196))
        left, middle = ("0", "") if not signed else (f"≤ \u2212{scale:.3g}", "0")
        painter.drawText(labels, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, left)
        painter.drawText(labels, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, middle)
        painter.drawText(labels, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"≥ {scale:.3g}")
        painter.restore()
