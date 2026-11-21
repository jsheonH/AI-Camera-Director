import pytest

from services.guidance_service import build_composition_guidance


IMAGE_SIZE = (1000, 1000)


def guidance(current, target, target_size=IMAGE_SIZE):
    return build_composition_guidance(
        current,
        target,
        current_image_size=IMAGE_SIZE,
        target_image_size=target_size,
    )


def test_move_subject_left():
    result = guidance([400, 200, 700, 800], [200, 200, 500, 800])
    assert result.horizontal == "Move the subject farther left."
    assert result.vertical is None
    assert result.scale is None


def test_move_subject_right():
    result = guidance([300, 200, 600, 800], [370, 200, 670, 800])
    assert result.horizontal == "Move the subject slightly right."


def test_include_more_background():
    result = guidance([300, 200, 700, 800], [350, 300, 650, 700])
    assert result.scale == "Include more background around the subject."


def test_move_closer():
    result = guidance([350, 300, 650, 700], [300, 200, 700, 800])
    assert result.scale == "Move closer to make the subject larger in the frame."


def test_add_headroom():
    result = guidance([300, 100, 700, 700], [300, 200, 700, 800])
    assert result.vertical == "Leave more space above the subject."


def test_already_close_uses_thresholds():
    result = guidance([300, 200, 700, 800], [320, 220, 720, 820])
    assert result.horizontal is None
    assert result.vertical is None
    assert result.scale is None
    assert result.summary == "Your framing is already close to the recommendation."
    assert 0 < result.severity < 0.1


def test_boxes_are_normalized_independently():
    result = guidance(
        [300, 200, 700, 800],
        [150, 100, 350, 400],
        target_size=(500, 500),
    )
    assert result.current_bbox == result.target_bbox
    assert result.summary == "Your framing is already close to the recommendation."


@pytest.mark.parametrize(
    "current,target,current_size,target_size",
    [
        ([300, 200, 300, 800], [300, 200, 700, 800], IMAGE_SIZE, IMAGE_SIZE),
        ([-1, 200, 700, 800], [300, 200, 700, 800], IMAGE_SIZE, IMAGE_SIZE),
        ([300, 200, 700, 800], [300, 200, 1100, 800], IMAGE_SIZE, IMAGE_SIZE),
        ([300, 200, 700, 800], [300, 200, 700, 800], (0, 1000), IMAGE_SIZE),
        ([300, 200, 700], [300, 200, 700, 800], IMAGE_SIZE, IMAGE_SIZE),
    ],
)
def test_invalid_inputs(current, target, current_size, target_size):
    with pytest.raises(ValueError):
        build_composition_guidance(current, target, current_size, target_size)
