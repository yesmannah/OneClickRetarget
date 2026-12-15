"""The window, driven without a screen."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from conftest import sample  # noqa: E402


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    from oneclickretarget.app import MainWindow
    from oneclickretarget.viewport import configure_surface_format

    configure_surface_format()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow()
    # keep the test away from the user's saved settings
    from PySide6.QtCore import QSettings

    window.settings = QSettings(str(tmp_path_factory.mktemp("settings") / "settings.ini"), QSettings.Format.IniFormat)
    window.load(0, sample("alpha.glb"))
    window.load(1, sample("beta.glb"))
    yield window
    window.close()
    app.processEvents()


def test_loads_and_lists_only_source_animations(window):
    assert window.session.retargeter is not None
    assert window.animation_list.count() == 4
    # nothing plays after loading: both characters stand in their reference pose until an animation is clicked
    assert window.current is None and window.animation_list.currentRow() == -1
    assert window.cache["source"][0].shape[0] == 1 and window.cache["target"][0].shape[0] == 1
    assert window.export_button.text() == "Retarget 0 Animations..."
    window.animation_list.setCurrentRow(0)
    assert window.current.name == "Walk"
    assert window.cache["target"][0].shape[0] == 41  # the target follows every frame
    assert window.export_button.text() == "Retarget 1 Animation..."


def test_pick_bones_by_hand(window):
    panel = window.bone_panels[1]
    panel.enabled_box.setChecked(True)
    # prefilled with what the detection found
    assert panel.combos["pelvis"].currentText() == "Hips"
    assert panel.combos["chest"].currentText() == "Spine2"
    assert panel.combos["left_foot"].currentText() == "LeftToeBase"
    assert window.session.target_info.how == "bones picked by hand"
    assert window.session.retargeter is not None

    # an impossible pick: the log names the bone and nothing is retargeted
    combo = panel.combos["left_hand"]
    combo.setCurrentIndex(combo.findText("RightHand"))
    combo.activated.emit(combo.currentIndex())
    assert window.session.retargeter is None
    assert "Left Hand 'RightHand' has to be a bone below Left Upper Arm 'LeftArm'" in window.log.toPlainText()
    assert not window.export_button.isEnabled()

    # a different but valid pick rebuilds the preview: the leg now stops at the ankle
    combo.setCurrentIndex(combo.findText("LeftHand"))
    combo.activated.emit(combo.currentIndex())
    foot = panel.combos["left_foot"]
    foot.setCurrentIndex(foot.findText("LeftFoot"))
    foot.activated.emit(foot.currentIndex())
    leg = next(pair for pair in window.session.retargeter.pairs if pair.name == "LeftLeg")
    assert [window.session.target.skeleton.names[bone] for bone in leg.target_bones][-1] == "LeftFoot"
    panel.enabled_box.setChecked(False)
    assert window.session.target_manual is None and window.session.target_info.how.startswith("body parts were found")


def test_swap(window):
    window.swap()
    assert window.session.source.name == "beta" and window.session.target.name == "alpha"
    assert window.animation_list.count() == 0  # beta has no animations
    window.swap()
    assert window.animation_list.count() == 4


def test_clear_source_and_target(window):
    from conftest import sample as sample_file

    assert window.clear_buttons[0].isEnabled() and window.clear_buttons[1].isEnabled()
    window.clear_character(1)
    assert window.session.target is None and window.session.retargeter is None
    assert window.path_edits[1].text() == "" and not window.clear_buttons[1].isEnabled()
    assert window.animation_list.count() == 4  # the source is still there
    assert not window.export_button.isEnabled()
    window.clear_character(0)
    assert window.session.source is None and window.animation_list.count() == 0 and window.current is None
    window.clear_character(0)  # nothing left to remove: no error
    window.load(0, sample_file("alpha.glb"))
    window.load(1, sample_file("beta.glb"))
    assert window.session.retargeter is not None and window.animation_list.count() == 4


def test_export_from_the_window(window, tmp_path, monkeypatch):
    from oneclickretarget import app as app_module

    monkeypatch.setattr(app_module.ExportDialog, "exec", lambda self: QtWidgets.QDialog.DialogCode.Accepted)
    window.settings.setValue("output_folder", str(tmp_path))
    window.animation_list.selectAll()
    assert window.export_button.text() == "Retarget 4 Animations..."
    window.export()
    assert sorted(os.listdir(tmp_path)) == ["Squat_RTG.glb", "Stretch_RTG.glb", "Walk_RTG.glb", "Wave_RTG.glb"]
    log = window.log.toPlainText()
    assert "VERDICT: every measured chain follows the source within the tolerance." in log
    assert "Exported 4 animations" in window.status.text()


def test_preview_transform_and_ik_option(window):
    spins = window.transform_spins[1]
    spins[0].setValue(0.5)   # location X
    spins[4].setValue(90.0)  # rotation Y
    spins[6].setValue(2.0)   # scale
    actor = window.viewport.actors[1]
    assert list(actor.user_location) == [0.5, 0.0, 0.0] and actor.user_rotation[1] == 90.0 and actor.user_scale == 2.0
    model = window.viewport._model_matrix(actor)
    assert model[0, 3] == pytest.approx(actor.offset_x + 0.5, abs=0.5)  # moved, give or take Stay in Place
    spins[0].setValue(0.0); spins[4].setValue(0.0); spins[6].setValue(1.0)

    window.option_boxes["enable_ik"].setChecked(True)
    assert window.session.options.enable_ik and len(window.session.retargeter.ik_limbs) == 4
    window.option_boxes["enable_ik"].setChecked(False)
    assert not window.session.retargeter.ik_limbs
    assert window.option_boxes["overwrite_existing"].isChecked()


def test_save_target_transform_is_off_by_default(window):
    assert not window.save_transform_box.isChecked()
    assert not window.session.options.apply_target_transform
