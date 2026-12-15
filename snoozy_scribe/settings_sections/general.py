"""Settings › General: launch at login, theme and toast position, loading
notices, where models live, the settings folder, updates and repair, then
Permissions (settings_sections/permissions.py) as the last group.

The downloaded-models list covers the whole shared Hugging Face cache, with
each repo's users (dictation, transcription, the server's roles). The old
data/models folder, still read as a fallback, is listed until deleted.
Scans, sizes and deletes run on daemon threads; results come back through
callAfter. Main thread only, except where noted.
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable

import AppKit
import Foundation
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui, feather, paths, settings_store
from snoozy_scribe import models as local_models
from snoozy_scribe.config import setting
from snoozy_scribe.dictation.appearance import THEMES, TOAST_POSITIONS, AppearanceSettings
from snoozy_scribe.dictation.permissions import running_as_bundle
from snoozy_scribe.feather_mark import MarkView
from snoozy_scribe.local_llm import DEFAULT_CLEANUP_MODEL
from snoozy_scribe.login_item import login_item_enabled, set_login_item
from snoozy_scribe.server import models
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.settings_sections.controls import set_on, switch
from snoozy_scribe.settings_sections.permissions import PermissionsSection
from snoozy_scribe.sysutil import folder_bytes
from snoozy_scribe.settings_sections.model_picker import (
    ModelStatus,
    fill,
    set_warning,
    short,
    size_text,
    warning_line,
)

log = logging.getLogger(__name__)

THEME_LABELS = {"system": "System", "light": "Light", "dark": "Dark"}
TOAST_POSITION_LABELS = {
    "top_right": "Top right",
    "top_left": "Top left",
    "bottom_right": "Bottom right",
    "bottom_left": "Bottom left",
}
# Loading-notice switches: notifications.loading_<kind> in config.yaml.
NOTICE_LABELS = {
    "chat": "Chat",
    "stt": "Speech to text",
    "tts": "Text to speech",
    "dictation": "Dictation",
    "preload": "Dictation preload on wake or unlock",
}
ROLE_LABELS = {"chat": "Server chat", "stt": "Server speech to text", "tts": "Server text to speech"}


FOLDER_HELP = (
    "Every model the app uses, shared with other MLX tools. Models already downloaded "
    "stay in the old folder when you choose another."
)


def _tilde(path) -> str:
    return str(path).replace(str(Foundation.NSHomeDirectory()), "~", 1)


def _show_in_finder(directory) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log.warning("settings: couldn't create %s: %s", directory, e)
        return
    url = Foundation.NSURL.fileURLWithPath_(str(directory))
    AppKit.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([url])


def model_users() -> dict[str, list[str]]:
    """Repo -> what uses it, from the effective config and the server roles."""
    config = settings_store.effective_config_or_empty()
    cleanup = config.get("transcript_cleanup") if isinstance(config.get("transcript_cleanup"), dict) else {}
    users: dict[str, list[str]] = {}

    def add(repo, label):
        if repo:
            users.setdefault(str(repo), []).append(label)

    dictation_whisper, dictation_cleanup = local_models.dictation_models(config)
    add(dictation_whisper, "Dictation")
    add(dictation_cleanup, "Dictation cleanup")
    add(local_models.transcription_model(config), "Transcription")
    add(cleanup.get("model", DEFAULT_CLEANUP_MODEL), "Transcript cleanup")
    for role in models.ROLES:
        add(models.assigned(role), ROLE_LABELS[role])
    return users


def _paint_colourway(colourway: str, oval) -> None:
    """A swatch: the colourway's gradient, top-left to bottom-right; Native
    in labelColor, as macOS tints it."""
    _name, start, end = feather.COLOURWAYS[colourway]
    if colourway == "native":
        AppKit.NSColor.labelColor().setFill()
        oval.fill()
        return
    colours = [
        AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*(int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)), 1)
        for h in (start, end)
    ]
    AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(*colours).drawInBezierPath_angle_(oval, -45)


class GeneralSection:
    title = "General"
    symbol = "gearshape"

    def __init__(
        self,
        appearance: AppearanceSettings,
        server: ServerController,
        status: ModelStatus,
        *,
        on_check_updates: Callable[[], None] | None = None,
        on_repair: Callable[[], None] | None = None,
        permissions: PermissionsSection | None = None,
    ) -> None:
        self._appearance = appearance
        self._permissions = permissions
        self._permissions_view = None
        self._server = server
        self._status = status
        self._downloader = status.downloader
        self._on_check_updates = on_check_updates
        self._on_repair = on_repair
        self._targets: list = []
        self._listed_scan: dict | None = None
        self._last_active: str | None = None
        self._legacy_size: int | None = None

    # --- build ---------------------------------------------------------------

    def build(self):
        t = self._targets
        self._login = AppKit.NSSwitch.alloc().init()
        login_target = cocoa_ui.ActionTarget(lambda _s: self._login_changed())
        t.append(login_target)
        self._login.setTarget_(login_target)
        self._login.setAction_("perform:")
        self._login_warning, self._login_warning_text = warning_line()
        startup = cocoa_ui.group(
            [cocoa_ui.row("Launch at login", self._login), self._login_warning], heading="Startup"
        )

        self._theme = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            [THEME_LABELS[th] for th in THEMES], AppKit.NSSegmentSwitchTrackingSelectOne, None, None
        )
        theme_target = cocoa_ui.ActionTarget(
            lambda _s: self._appearance.set(theme=THEMES[self._theme.selectedSegment()])
        )
        t.append(theme_target)
        self._theme.setTarget_(theme_target)
        self._theme.setAction_("perform:")
        self._toast_position = cocoa_ui.popup(
            [(TOAST_POSITION_LABELS[p], p) for p in TOAST_POSITIONS],
            lambda _s: self._appearance.set(toast_position=TOAST_POSITIONS[self._toast_position.indexOfSelectedItem()]),
            t,
            160,
        )
        self._icon_swatches = {}
        icon_rows = []
        for key, title in (("icon_light", "Icon in Light mode"), ("icon_dark", "Icon in Dark mode")):
            row, self._icon_swatches[key] = cocoa_ui.swatches(
                [(c, feather.COLOURWAYS[c][0]) for c in feather.COLOURWAY_IDS],
                _paint_colourway,
                lambda c, k=key: self._appearance.set(**{k: c}),
            )
            icon_rows.append(cocoa_ui.row(title, row))
        look = cocoa_ui.group(
            [
                cocoa_ui.row("Theme", self._theme),
                cocoa_ui.row("Toast position", self._toast_position),
                *icon_rows,
                self._icon_preview(),
            ],
            heading="Appearance",
            help="Glass follows your Mac's own settings (System Settings › Appearance and Accessibility). "
            "The menu bar picks the icon by its own appearance, which follows your wallpaper; Native "
            "matches the system's menu-bar icons.",
        )

        self._notices = {
            kind: switch(lambda on, k=kind: settings_store.set_override(f"loading_{k}", on, "notifications"), t)
            for kind in NOTICE_LABELS
        }
        notices = cocoa_ui.group(
            [cocoa_ui.row(NOTICE_LABELS[kind], control) for kind, control in self._notices.items()],
            heading="Loading notices",
            help="Shown while a model loads after being unloaded.",
        )

        self._folder = cocoa_ui.label("", secondary=True)
        self._folder.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        self._folder.setSelectable_(True)
        show = cocoa_ui.button("Show in Finder", lambda _s: _show_in_finder(local_models.cache_dir()[0]), t)
        show.setImage_(cocoa_ui.symbol("folder", 13))
        show.setImagePosition_(AppKit.NSImageLeading)
        choose = cocoa_ui.button("Choose…", lambda _s: self._choose_model_folder(), t)
        folder_group = cocoa_ui.group(
            [cocoa_ui.row(self._folder, show, choose)],
            heading="Model folder",
            help=FOLDER_HELP,
        )
        self._folder_help = folder_group.arrangedSubviews()[-1]

        settings_label = cocoa_ui.label(_tilde(paths.SETTINGS_DIR), secondary=True)
        settings_label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        settings_label.setSelectable_(True)
        show_settings = cocoa_ui.button("Show in Finder", lambda _s: _show_in_finder(paths.SETTINGS_DIR), t)
        show_settings.setImage_(cocoa_ui.symbol("folder", 13))
        show_settings.setImagePosition_(AppKit.NSImageLeading)
        files = cocoa_ui.group(
            [cocoa_ui.row(settings_label, show_settings)],
            heading="Settings folder",
            help="config.yaml, vocabularies and prompt overrides.",
        )

        groups = [startup, look, notices, folder_group]
        self._cache_group = self._cache_view()
        groups.append(self._cache_group)
        self._legacy_group = self._legacy_view()
        groups.append(self._legacy_group)
        groups.append(files)
        if self._on_check_updates is not None:
            groups.append(
                cocoa_ui.group(
                    [cocoa_ui.row("Check for a newer version", cocoa_ui.button("Check Now", lambda _s: self._on_check_updates(), t))],
                    heading="Updates",
                )
            )
        if self._on_repair is not None:
            groups.append(
                cocoa_ui.group(
                    [cocoa_ui.row("Reinstall the app's libraries", cocoa_ui.button("Repair Installation…", lambda _s: self._on_repair(), t))],
                    heading="Maintenance",
                    help="Settings, vocabularies and models are kept.",
                )
            )
        if self._permissions is not None:
            self._permissions_view = self._permissions.build()
            groups.append(self._permissions_view)
        self._column = cocoa_ui.stack(groups, spacing=20, fill=True)
        self._refresh()
        return self._column

    def _icon_preview(self):
        """A light and a dark menu-bar strip, each with the idle feather and
        the quill writing (still)."""
        chips = []
        for name, white in ((AppKit.NSAppearanceNameAqua, 0.95), (AppKit.NSAppearanceNameDarkAqua, 0.17)):
            marks = [
                MarkView.alloc().initWithAppearance_size_imageFor_(self._appearance, size, image_for)
                for size, image_for in (
                    (feather.GLYPH_PT, feather.glyph),
                    (feather.WRITING_PT, lambda c: feather.frame(feather.STILL_FRAME, c)),
                )
            ]
            chip = cocoa_ui.stack(marks, vertical=False, spacing=10)
            chip.setEdgeInsets_(AppKit.NSEdgeInsets(3, 10, 3, 10))
            chip.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name))
            chip.setWantsLayer_(True)
            chip.layer().setCornerRadius_(6)
            chip.layer().setBackgroundColor_(AppKit.NSColor.colorWithWhite_alpha_(white, 1).CGColor())
            chips.append(chip)
        title = cocoa_ui.label("Preview", secondary=True)
        return cocoa_ui.row(title, cocoa_ui.stack(chips, vertical=False, spacing=8))

    def _cache_view(self):
        """The "Downloaded models" group from the last scan."""
        rows = []
        scan = self._status.scan
        if scan is None:
            rows.append(cocoa_ui.row(cocoa_ui.label("Reading the cache…", secondary=True)))
        elif not scan["cached"]:
            rows.append(cocoa_ui.row(cocoa_ui.label("No models in the cache.", secondary=True)))
        else:
            active = self._downloader.active_repo
            users = model_users()
            for repo, size in scan["cached"]:
                name = cocoa_ui.label(repo)
                name.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
                used = ", ".join(users.get(repo, [])) or "not used"
                detail = cocoa_ui.label(f"{size_text(size)} · {used}", size=12, secondary=True)
                detail.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
                trash = AppKit.NSButton.buttonWithImage_target_action_(
                    cocoa_ui.symbol("trash", 14, f"Delete {repo}"), None, None
                )
                target = cocoa_ui.ActionTarget(lambda _s, r=repo: self._delete(r))
                self._targets.append(target)
                trash.setTarget_(target)
                trash.setAction_("perform:")
                trash.setBordered_(False)
                trash.setContentTintColor_(AppKit.NSColor.secondaryLabelColor())
                trash.setToolTip_("Delete…")
                trash.setEnabled_(repo != active)
                rows.append(cocoa_ui.row(cocoa_ui.stack([name, detail], spacing=2), trash))
        return cocoa_ui.group(rows, heading="Downloaded models", help="Every model in the shared Hugging Face cache.")

    def _legacy_view(self):
        """The old data/models folder: size, Show in Finder and (default path only) Delete."""
        legacy = local_models.legacy_model_dir()
        t = self._targets
        size = "measuring…" if self._legacy_size is None else size_text(self._legacy_size)
        text = cocoa_ui.label(f"{_tilde(legacy)} · {size}", secondary=True)
        text.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        controls = [text, cocoa_ui.button("Show in Finder", lambda _s: _show_in_finder(legacy), t)]
        if legacy == paths.resolve(paths.DEFAULT_MODEL_DIR):
            controls.append(cocoa_ui.button("Delete…", lambda _s: self._delete_legacy(), t))
        view = cocoa_ui.group(
            [cocoa_ui.row(*controls)],
            heading="Old model folder",
            help="Models an older version downloaded. They are still used until this folder is deleted.",
        )
        view.setHidden_(not self._legacy_present())
        return view

    def _legacy_present(self) -> bool:
        legacy = local_models.legacy_model_dir()
        try:
            return legacy.is_dir() and any(p.name != ".DS_Store" for p in legacy.iterdir())
        except OSError:
            return False

    def _replace(self, old, new):
        index = list(self._column.arrangedSubviews()).index(old)
        self._column.insertArrangedSubview_atIndex_(new, index)
        fill(new, self._column)
        self._column.removeArrangedSubview_(old)
        old.removeFromSuperview()
        return new

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._status.add_listener(self._status_changed)
        self._appearance.add_listener(self._refresh_icons)
        self._refresh()
        self._status.rescan()
        self._measure_legacy()
        if self._permissions is not None:
            self._permissions.did_show()

    def did_hide(self) -> None:
        self._status.remove_listener(self._status_changed)
        self._appearance.remove_listener(self._refresh_icons)
        if self._permissions is not None:
            self._permissions.did_hide()

    def reveal(self, anchor: str) -> None:
        """Scroll the group named `anchor` ("Permissions") into view."""
        if anchor == "Permissions" and self._permissions_view is not None:
            # After the window's first layout, so the scroll view has its size.
            callAfter(self._scroll_to, self._permissions_view)

    @staticmethod
    def _scroll_to(view) -> None:
        window = view.window()
        if window is not None:
            window.layoutIfNeeded()
        view.scrollRectToVisible_(view.bounds())

    def _status_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_active or self._status.scan is not self._listed_scan:
            self._last_active = active
            self._listed_scan = self._status.scan
            self._cache_group = self._replace(self._cache_group, self._cache_view())
        self._refresh_folder()

    def _measure_legacy(self) -> None:
        if not self._legacy_present():
            self._legacy_group.setHidden_(True)
            return

        def work() -> None:
            size = folder_bytes(local_models.legacy_model_dir())
            callAfter(self._legacy_measured, size)

        threading.Thread(target=work, name="legacy-size", daemon=True).start()

    def _legacy_measured(self, size: int) -> None:
        self._legacy_size = size
        self._legacy_group = self._replace(self._legacy_group, self._legacy_view())

    # --- refreshing ----------------------------------------------------------

    def _refresh(self) -> None:
        on = login_item_enabled()
        self._login.setState_(AppKit.NSControlStateValueOn if on else AppKit.NSControlStateValueOff)
        self._theme.setSelectedSegment_(THEMES.index(self._appearance.theme))
        self._toast_position.selectItemAtIndex_(TOAST_POSITIONS.index(self._appearance.toast_position))
        self._refresh_icons()
        config = settings_store.effective_config_or_empty()
        for kind, control in self._notices.items():
            set_on(control, bool(setting(config, f"loading_{kind}", "notifications")))
        self._refresh_folder()

    def _refresh_icons(self) -> None:
        for key, views in self._icon_swatches.items():
            cocoa_ui.select_swatch(views, getattr(self._appearance, key))

    def _refresh_folder(self) -> None:
        directory, source = local_models.cache_dir()
        self._folder.setStringValue_(_tilde(directory))
        # Say where an inherited folder comes from; a chosen one needs no note.
        origin = f" From {source}." if source in ("HF_HUB_CACHE", "HF_HOME") else ""
        self._folder_help.setStringValue_(FOLDER_HELP + origin)

    def _choose_model_folder(self) -> None:
        chosen = cocoa_ui.choose_path(directories=True, initial_dir=str(local_models.cache_dir()[0]))
        if not chosen:
            return
        settings_store.set_override("model_cache_dir", _tilde(chosen))
        self._refresh_folder()
        # The model libraries fix their cache path when they load.
        if not running_as_bundle():
            cocoa_ui.alert("Restart to use the new folder", "Quit and start the app again to use the new model folder.")
        elif cocoa_ui.ask_yes_no("Relaunch", "Relaunch now to use the new model folder?"):
            cocoa_ui.relaunch()

    # --- actions -------------------------------------------------------------

    def _login_changed(self) -> None:
        error = set_login_item(self._login.state() == AppKit.NSControlStateValueOn)
        set_warning(self._login_warning, self._login_warning_text, error)
        self._refresh()

    def _delete(self, repo: str) -> None:
        if repo == self._downloader.active_repo:
            return
        if not cocoa_ui.ask_yes_no(
            f"Delete {short(repo)}?",
            f"This removes {repo} from the shared Hugging Face cache. Other apps that use it will need to download it again.",
            yes_title="Delete",
            no_title="Cancel",
            destructive=True,
        ):
            return
        assigned_roles = [role for role in models.ROLES if models.assigned(role) == repo]

        def work() -> None:
            # Its engine, if one runs, whether or not a role uses it (#165).
            self._server.stop_model(repo)
            try:
                models.delete_repo(repo)
                error = None
            except Exception as e:
                log.exception("settings: couldn't delete %s", repo)
                error = str(e)
            callAfter(self._deleted, repo, assigned_roles, error)

        threading.Thread(target=work, name="models-delete", daemon=True).start()

    def _deleted(self, repo: str, assigned_roles: list[str], error: str | None) -> None:
        if error:
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            cocoa_ui.alert(f"Couldn't delete {short(repo)}", error)

        def change(saved: dict) -> None:
            added = saved.get("added")
            if isinstance(added, dict):
                for role, repos in list(added.items()):
                    if isinstance(repos, list):
                        added[role] = [r for r in repos if r != repo]
            assigned = saved.get("models")
            if isinstance(assigned, dict):
                for role in assigned_roles:
                    if repo != models.default_model(role):
                        assigned.pop(role, None)

        models.update_server_state(change)
        self._status.forget(repo)
        self._status.rescan()

    def _delete_legacy(self) -> None:
        legacy = local_models.legacy_model_dir()
        if legacy != paths.resolve(paths.DEFAULT_MODEL_DIR):
            return
        if not cocoa_ui.ask_yes_no(
            "Delete the old model folder?",
            "Models not yet in the shared cache will download again on next use.",
            yes_title="Delete",
            no_title="Cancel",
            destructive=True,
        ):
            return

        def work() -> None:
            shutil.rmtree(legacy, ignore_errors=True)
            callAfter(self._legacy_deleted)

        threading.Thread(target=work, name="legacy-delete", daemon=True).start()

    def _legacy_deleted(self) -> None:
        self._legacy_group.setHidden_(True)
        self._status.rescan()

