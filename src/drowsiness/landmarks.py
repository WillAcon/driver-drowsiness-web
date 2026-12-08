"""MediaPipe FaceMesh landmark indices used by the analyzers.

Indices follow the public FaceMesh topology (468 base points plus iris points).
Keeping them in one module avoids duplicating magic numbers across the
detection logic and the interface.
"""

from __future__ import annotations

#: Six points per eye used by the Eye Aspect Ratio, in EAR order:
#: (left corner, upper-left, upper-right, right corner, lower-right, lower-left).
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (263, 387, 385, 362, 380, 373)

#: Inner-lip vertical pairs and mouth corners used by the Mouth Aspect Ratio.
MOUTH_VERTICAL_PAIRS = ((13, 14), (82, 87), (312, 317))
MOUTH_CORNERS = (78, 308)

#: Points used for head pose estimation with solvePnP.
HEAD_POSE_INDICES = (1, 152, 33, 263, 61, 291)
