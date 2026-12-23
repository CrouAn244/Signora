"""Mẫu prompt sinh ảnh. Đổi nội dung thì tăng PROMPT_VERSION.

Prompt không chứa nghĩa của ký hiệu, tên clip hay ID người: nghĩa dễ kéo mô hình vẽ một ký hiệu
khác, còn hai mục kia chỉ được ở lại máy.
"""

import hashlib

PROMPT_VERSION = "vsl-illustration-1"

_TEMPLATE = """\
Create ONE illustration of a sign-language pose. This is step {step} of {count} of a single sign.

Two reference images are attached:
1. frame.png: a photo that shows the exact pose, hand shapes, palm directions and facial expression.
2. stick.png: a stick figure of the same pose at the same position. Orange lines are the signer's
   RIGHT hand, blue lines are the signer's LEFT hand. The thumb is the darkest line of each hand.

Copy the POSE exactly:
- the shape of each hand: which fingers are extended, bent, touching or spread;
- the direction of each palm and of the fingers;
- which hand is which, and where it is relative to the face and the torso. Do not mirror the image;
- the facial expression: mouth shape, eyes, gaze, nose and eyebrows, and the tilt of the head;
- if a hand rests or is not visible in the photo, keep it that way.

Draw a FICTIONAL character, the same one for every image:
- a young adult with short black hair, a round face, a plain teal long-sleeved T-shirt, no glasses,
  no jewellery, no logo;
- clean flat vector style, even soft light, plain light grey background, upper body facing the
  viewer, both hands fully inside the image, exactly five fingers on each hand.

Do NOT copy the person in the photo: not their face, hair, skin marks, clothes, accessories or
surroundings. Do not include any text, caption, arrow, watermark, sign, name tag or logo.
Output one PNG image, at least 1024 pixels on the short side, and nothing else.
"""


def build_prompt(step: int, count: int) -> str:
    if not 1 <= step <= count:
        raise ValueError("bước ngoài phạm vi")
    return _TEMPLATE.format(step=step, count=count)


def prompt_sha256(step: int, count: int) -> str:
    return hashlib.sha256(build_prompt(step, count).encode()).hexdigest()
