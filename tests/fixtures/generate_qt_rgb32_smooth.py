"""Regenerate the opaque ordinary-export oracle in the VoxPlane Qt environment."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, qVersion
from PySide6.QtGui import QImage


def reference(width, height):
    y, x = np.indices((height, width))
    pixels = np.stack([(19*x + 11*y) % 256, (x//4 % 2)*140 + 72, (7*x + y) % 256], axis=2).astype("uint8")
    # RGB888 describes the input buffer only. Qt chooses the filter from the
    # capture's format at scaled(), not from the layout of the source bytes.
    capture = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format_RGB888).convertToFormat(
        QImage.Format_RGB32)
    image = capture.scaled(512, 512, Qt.KeepAspectRatio, Qt.SmoothTransformation).convertToFormat(QImage.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    rgb = rows[:, :image.width()*3].reshape(image.height(), image.width(), 3)
    return rgb.transpose(2, 0, 1).copy()  # Channel planes compress independently.


if __name__ == "__main__":
    if qVersion() != "6.11.1":
        raise RuntimeError("Use the measured VoxPlane Qt 6.11.1 reference")
    np.savez_compressed(Path(__file__).with_name("qt_rgb32_smooth.npz"),
                        landscape=reference(823, 607), portrait=reference(607, 823))
