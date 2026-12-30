from agent_harness.manipulation import compact, feedback


def move(x=0, y=0, z=0):
    return dict(skill="move", args=dict(x=x, y=y, z=z))


def view(y, z=196, gap=89):
    xyz = [268, y, z]
    return dict(data=dict(xyz_mm=xyz, opening_mm=gap, execution=dict(
        skill="move", status="blocked", stage="move", visibility_retreat=True, grip_changed=False,
        actual_mm=xyz, opening_mm=gap,
    )))


def test_do_not_retry_rescaled_motion_after_local_visibility_retrace():
    past = [dict(frame=view(92), action=move(y=60)), dict(frame=view(118), action=move(y=34)),
            dict(frame=view(126), action=move(z=60))]
    now = view(126, 197)
    lost = feedback.occluded_directions(past, now)
    assert len(lost) == 3
    request = dict(memory={"lost_camera_directions_mm": lost}, view=now)
    assert compact.repeats_direction(request, move(y=75, x=-5))
    assert compact.repeats_direction(request, move(z=27))
    assert not compact.repeats_direction(request, move(y=-30))
    assert not compact.repeats_direction(request, move(x=25))
    assert len(feedback.occluded_directions(past, view(195))) == 1
    assert not feedback.occluded_directions(past, view(125, gap=52))
    now["data"]["execution"].pop("visibility_retreat")
    assert not feedback.occluded_directions(past, now)
