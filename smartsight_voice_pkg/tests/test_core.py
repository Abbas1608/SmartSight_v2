from conftest import det
from smartsight_voice.delta_filter import DeltaFilter
from smartsight_voice.models import Alert, Prox
from smartsight_voice.phrasebook import PhraseBook
from smartsight_voice.spatial import analyze, direction_of, proximity_of
from smartsight_voice.vocab import canonical, info_for


# ---------------------------------------------------------------- vocab
def test_aliases():
    assert canonical("Dining Table") == "table"
    assert canonical("stairs-descending") == "stairs_down"
    assert canonical("Auto Rickshaw") == "auto_rickshaw"
    assert info_for("something_new").name == "something new"        # unknown class still speakable


# ---------------------------------------------------------------- spatial
def test_direction(cfg):
    cam = cfg["camera"]
    assert direction_of(det("x", cx=0.5, w=0.1), cam) == 0
    assert direction_of(det("x", cx=0.5 + 0.05, w=0.05), cam) == 0
    assert direction_of(det("x", cx=0.2, w=0.1), cam) == -2
    assert direction_of(det("x", cx=0.9, w=0.1), cam) == 2
    assert direction_of(det("x", cx=0.65, w=0.1), cam) == 1
    assert direction_of(det("x", cx=0.7, w=0.8), cam) == 0              # wide object covering the centre


def test_proximity_geometry(cfg):
    p = cfg["proximity"]
    assert proximity_of(det("x", bottom=0.5, w=0.1, h=0.1), False, p) == Prox.FAR
    assert proximity_of(det("x", bottom=0.8, w=0.2, h=0.2), False, p) == Prox.MEDIUM
    assert proximity_of(det("x", bottom=0.95, w=0.4, h=0.3), False, p) == Prox.NEAR
    assert proximity_of(det("x", bottom=1.0, w=0.8, h=0.6), False, p) == Prox.IMMEDIATE


def test_proximity_distance_overrides_geometry(cfg):
    p = cfg["proximity"]
    assert proximity_of(det("x", dist=0.6), False, p) == Prox.IMMEDIATE
    assert proximity_of(det("x", dist=1.5), False, p) == Prox.NEAR
    assert proximity_of(det("x", dist=9.0), False, p) == Prox.FAR


# ---------------------------------------------------------------- phrases
def _alert(cfg, cls, cx=0.5, bottom=1.0, w=0.8, h=0.6, reason="new", **kw):
    return Alert(analyze(det(cls, cx=cx, bottom=bottom, w=w, h=h, **kw), cfg), reason)


def test_user_example_table_in_front(cfg):
    u = PhraseBook(cfg).compose([_alert(cfg, "dining table")])
    assert u is not None
    assert u.text == "Stop, table in front."


def test_stairs_going_down(cfg):
    u = PhraseBook(cfg).compose([_alert(cfg, "stairs_down", bottom=0.95, w=0.4, h=0.3)])
    assert u is not None
    assert u.text == "Careful, stairs going down in front."
    assert u.priority == 0


def test_immediate_critical_uses_exclamation(cfg):
    u = PhraseBook(cfg).compose([_alert(cfg, "stairs_down")])
    assert u is not None
    assert u.text == "Stop! Stairs going down in front."


def test_vehicle_approaching_side(cfg):
    u = PhraseBook(cfg).compose([_alert(cfg, "car", cx=0.95, bottom=0.95, w=0.1, h=0.3, approaching=True)])
    assert u is not None
    assert "approaching from your right" in u.text and u.priority == 0


def test_merge_same_class_and_limit(cfg):
    pb = PhraseBook(cfg)
    a = [_alert(cfg, "chair", cx=0.1, bottom=0.8, w=0.1, h=0.2), _alert(cfg, "chair", cx=0.12, bottom=0.8, w=0.1, h=0.2),
         _alert(cfg, "person", cx=0.9, bottom=0.8, w=0.1, h=0.3), _alert(cfg, "bench", cx=0.5, bottom=0.8, w=0.1, h=0.2)]
    u = pb.compose(a)
    assert u is not None
    assert "two chairs on your left" in u.text
    assert "Plus 1 more nearby." in u.text


def test_clock_face(cfg):
    cfg["alerts"]["use_clock_face"] = True
    u = PhraseBook(cfg).compose([_alert(cfg, "person", cx=0.7, bottom=0.8, w=0.1, h=0.3)])
    assert u is not None
    assert "o'clock" in u.text


def test_enumerate_phrases_cover_what_compose_says(cfg):
    pb = PhraseBook(cfg)
    phrases = set(pb.enumerate_phrases("all"))
    u = pb.compose([_alert(cfg, "pothole", cx=0.3, bottom=0.95, w=0.2, h=0.15)])
    assert u is not None
    assert u.text in phrases


# ---------------------------------------------------------------- delta filter
def run(f, cfg, frames):
    out = []
    for t, dets in frames:
        res = f.update([analyze(d, cfg) for d in dets], t)
        out.append(res)
    return out


def test_new_object_spoken_once_then_silent(cfg):
    f = DeltaFilter(cfg)
    d = det("chair", bottom=0.8, tid=1)
    res = run(f, cfg, [(i * 0.1, [d]) for i in range(30)])
    assert sum(len(r.alerts) for r in res) == 1


def test_confirm_frames_blocks_isolated_false_positives(cfg):
    cfg["alerts"]["confirm_frames"] = 3
    f = DeltaFilter(cfg)
    d = det("chair", bottom=0.8, tid=1)
    # single-frame blips, each more than forget_s apart: never confirmed -> silent
    res = run(f, cfg, [(0.0, [d]), (2.0, [d]), (4.0, [d]), (6.0, [d])])
    assert sum(len(r.alerts) for r in res) == 0
    # a steady object is confirmed on the 3rd frame
    f = DeltaFilter(cfg)
    res = run(f, cfg, [(i * 0.1, [d]) for i in range(5)])
    assert [len(r.alerts) for r in res] == [0, 0, 1, 0, 0]


def test_low_confidence_ignored(cfg):
    f = DeltaFilter(cfg)
    res = run(f, cfg, [(0.0, [det("chair", bottom=0.8, conf=0.2)])])
    assert not res[0].alerts


def test_getting_closer_announced(cfg):
    f = DeltaFilter(cfg)
    far = det("chair", bottom=0.5, w=0.1, h=0.1, tid=1)      # FAR (not spoken for obstacles)
    med = det("chair", bottom=0.8, w=0.2, h=0.2, tid=1)
    near = det("chair", bottom=0.95, w=0.4, h=0.3, tid=1)
    imm = det("chair", bottom=1.0, w=0.8, h=0.6, tid=1)
    res = run(f, cfg, [(0.0, [far]), (0.5, [med]), (2.0, [near]), (4.0, [imm])])
    reasons = [a.reason for r in res for a in r.alerts]
    assert reasons == ["new", "closer", "closer"]
    assert [a.obj.prox for r in res for a in r.alerts] == [Prox.MEDIUM, Prox.NEAR, Prox.IMMEDIATE]


def test_reminder_while_immediate(cfg):
    f = DeltaFilter(cfg)
    imm = det("table", bottom=1.0, w=0.8, h=0.6, tid=1)
    res = run(f, cfg, [(i * 0.5, [imm]) for i in range(20)])      # 10 s
    reasons = [a.reason for r in res for a in r.alerts]
    assert reasons[0] == "new" and reasons.count("reminder") == 2


def test_critical_far_is_spoken_obstacle_far_is_not(cfg):
    f = DeltaFilter(cfg)
    res = run(f, cfg, [(0.0, [det("stairs_down", bottom=0.5, w=0.1, h=0.1, tid=1), det("chair", bottom=0.5, w=0.1, h=0.1, tid=2)])])
    assert [a.obj.cls for a in res[0].alerts] == ["stairs_down"]


def test_path_clear_after_hazard_leaves(cfg):
    f = DeltaFilter(cfg)
    near = det("table", bottom=0.95, w=0.4, h=0.3, tid=1)
    frames = [(i * 0.1, [near]) for i in range(5)] + [(0.5 + i * 0.1, []) for i in range(30)]
    res = run(f, cfg, frames)
    assert sum(r.path_clear for r in res) == 1


def test_crowd_flag(cfg):
    f = DeltaFilter(cfg)
    people = [det("person", cx=0.1 + 0.1 * j, bottom=0.7, w=0.05, h=0.2, tid=j) for j in range(6)]
    res = run(f, cfg, [(0.0, people), (0.1, people)])
    assert res[0].crowd == 6 and res[1].crowd is None


def test_untracked_objects_do_not_spam(cfg):
    f = DeltaFilter(cfg)
    d = det("chair", bottom=0.8)          # no track id: key is class + side
    res = run(f, cfg, [(i * 0.1, [d]) for i in range(50)])
    assert sum(len(r.alerts) for r in res) == 1
