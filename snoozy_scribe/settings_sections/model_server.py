"""Settings › Model Server: who can reach the server, which model serves
each role, and whether they fit in memory.

Access is one choice of three (Closed to other apps / This Mac only / This
Mac and local network): a network bind includes this Mac, so "network but
not this Mac" isn't a real state. It maps onto `server.enabled` and
`server.lan_access` (#112); Closed keeps `lan_access` for next time. Closed
stops the gateway only: the engines Scribe runs for itself (dictation
cleanup, #196) keep running and keep their rows.

Choices go to the `server` dict in data/dictation-state.json, always merged
whole. Cache scans, Hub lookups, remote sizes and deletes run on daemon
threads and come back through callAfter; only the main thread touches the
views or writes the state file. Main thread only, except where noted.
"""

from __future__ import annotations

import logging
import threading
from urllib.parse import urlsplit

import AppKit
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui
from snoozy_scribe.server import models, stats
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.server.pool import MAX_ENGINES, SCRIBE_CLEANUP, SCRIBE_STT
from snoozy_scribe.sysutil import format_gb
from snoozy_scribe.settings_sections.controls import ListField, NumberField, advanced_area
from snoozy_scribe.settings_sections.model_picker import (
    ModelPickerRow,
    ModelStatus,
    fill,
    set_warning,
    short,
    warning_line,
)

log = logging.getLogger(__name__)

ROLE_LABELS = {"chat": "Chat", "stt": "Speech to text", "tts": "Text to speech"}
IDLE_ROLE_LABELS = {"chat": "Chat model", "stt": "Speech-to-text model", "tts": "Text-to-speech model"}
# Per-role idle choices (#164): minutes with their titles; "default",
# models.NEVER and models.PINNED (#165) are the other items.
IDLE_CHOICES = [
    (5, "After 5 minutes"),
    (15, "After 15 minutes"),
    (30, "After 30 minutes"),
    (60, "After 1 hour"),
    (240, "After 4 hours"),
]
IDLE_DEFAULT = "default"


def idle_minutes_title(minutes: float) -> str:
    """"5 min", "1.5 min": the default's minutes in the Default item."""
    return f"{minutes:g} min"


def idle_item_key(value) -> str:
    """A per-role idle popup item's key for a stored value (None: default)."""
    if value is None:
        return IDLE_DEFAULT
    if value in (models.NEVER, models.PINNED):
        return value
    return f"{float(value):g}"


SAMPLING_LABELS = {"temperature": "Temperature", "top_p": "Top P", "top_k": "Top K"}


# An engine row's label for each of Scribe's own models (#196, #204).
SCRIBE_LABELS = {SCRIBE_CLEANUP: "Dictation cleanup", SCRIBE_STT: "Dictation speech"}


def engine_detail(row: dict) -> str:
    """An engine row's secondary line: roles (and Scribe's own uses), state
    and memory (#165)."""
    labels = [ROLE_LABELS[role] for role in row["roles"]]
    labels += [SCRIBE_LABELS[owner] for owner in row.get("scribe", [])]
    roles = ", ".join(labels) or "no role"
    return f"{roles} · {row['state']} · {format_gb(row['memory_bytes'])}"


ACCESS_OFF = "off"
ACCESS_LOCAL = "local"
ACCESS_LAN = "lan"
# "Off" closes the gateway only: Scribe's own engines still run (#196).
ACCESS_ITEMS = [
    (ACCESS_OFF, "Closed to other apps"),
    (ACCESS_LOCAL, "This Mac only"),
    (ACCESS_LAN, "This Mac and local network"),
]

# Server keys the Advanced area writes; Reset to defaults removes exactly these.
ADVANCED_KEYS = ("port", "lan_port", "allowed_origins")


def validate_origins(values: list[str]) -> str | None:
    """None when every entry is an exact http(s) origin, else the first problem."""
    for value in values:
        parts = urlsplit(value)
        if (
            "*" in value
            or parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
        ):
            return f"{value!r} isn't an origin. Use the scheme, host and port only, such as http://localhost:3000."
    return None


class ModelServerSection:
    title = "Model Server"
    symbol = "server.rack"

    def __init__(self, server: ServerController, status: ModelStatus) -> None:
        self._server = server
        self._status = status
        self._downloader = status.downloader
        self._targets: list = []
        self._rows: dict[str, ModelPickerRow] = {}
        self._shown = False
        # Serving stats (#168): refreshed every 5 s while shown, read off
        # the main thread; a newer serial drops an older read.
        self._stats_repeater = cocoa_ui.Repeater(5.0, self._refresh_stats)
        self._stats_serial = 0
        # Running engines (#165): the same 5 s refresh, read off the main
        # thread, into one fixed row per possible engine.
        self._engines_repeater = cocoa_ui.Repeater(5.0, self._refresh_engines)
        self._engines_serial = 0
        self._engine_slots: list[dict] = []
        # A pinned role whose model was downloading pins once it lands (#165).
        self._last_download = self._downloader.active_repo
        self._downloader.add_listener(self._download_changed)

    # --- build ---------------------------------------------------------------

    def _role_row(self, role: str) -> ModelPickerRow:
        def pick(repo):
            self._assign(role, repo)

        def other(repo):
            old = models.assigned(role)

            def change(saved):
                models.add_to_choices(saved, role, repo)
                assigned = saved.get("models") if isinstance(saved.get("models"), dict) else {}
                assigned[role] = repo
                saved["models"] = assigned

            models.update_server_state(change)
            self._reassigned(role, old)

        return ModelPickerRow(
            ROLE_LABELS[role],
            self._status,
            self._targets,
            choices=lambda: models.role_choices(role, self._status.cached_ids()),
            current=lambda: models.assigned(role),
            default=lambda: models.default_model(role),
            has_override=lambda: self._has_override(role),
            on_pick=pick,
            on_reset=lambda: self._reset(role),
            on_other=other,
            allow_none=True,
            switch=(lambda: models.endpoint_enabled(role), lambda on: self._endpoint_changed(role, on)),
        )

    def build(self):
        t = self._targets
        self._access = cocoa_ui.popup(
            [(title, value) for value, title in ACCESS_ITEMS], lambda _s: self._access_picked(), t, 240
        )
        self._access.setAutoenablesItems_(False)
        self._status_label = cocoa_ui.label("", secondary=True)
        self._unload = cocoa_ui.button("Unload models", lambda _s: self._server.unload(), t)
        self._address = cocoa_ui.label("", secondary=True)
        self._address.setSelectable_(True)
        self._address_more = cocoa_ui.label("", size=11, secondary=True)
        self._address_more.setSelectable_(True)
        self._copy_address = cocoa_ui.button("Copy", lambda _s: self._copy(self._first_url()), t)
        self._address_row = cocoa_ui.row(
            "Address", cocoa_ui.stack([self._address, self._address_more], spacing=2), self._copy_address
        )
        self._key = cocoa_ui.label("", secondary=True)
        self._key.setSelectable_(True)
        self._key.setFont_(AppKit.NSFont.monospacedSystemFontOfSize_weight_(11, AppKit.NSFontWeightRegular))
        self._key.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        self._copy_key = cocoa_ui.button("Copy", lambda _s: self._copy(self._server.api_key()), t)
        regenerate = cocoa_ui.button("Regenerate…", lambda _s: self._regenerate(), t)
        self._key_row = cocoa_ui.row("API key", self._key, self._copy_key, regenerate)
        self._pin = cocoa_ui.label("", secondary=True)
        self._pin.setSelectable_(True)
        self._pin.setFont_(AppKit.NSFont.monospacedSystemFontOfSize_weight_(11, AppKit.NSFontWeightRegular))
        self._pin.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        self._copy_pin = cocoa_ui.button("Copy", lambda _s: self._copy(self._server.lan_pin()), t)
        export = cocoa_ui.button("Export…", lambda _s: self._export_certificate(), t)
        self._pin_row = cocoa_ui.row("Certificate", self._pin, self._copy_pin, export)
        # One row per running engine (at most MAX_ENGINES), filled by
        # _engines_loaded and hidden while unused.
        for _ in range(MAX_ENGINES):
            slot = {"model": None}
            slot["name"] = cocoa_ui.label("")
            slot["detail"] = cocoa_ui.label("", size=11, secondary=True)
            slot["kept"] = cocoa_ui.label("kept loaded", secondary=True)
            slot["unload"] = cocoa_ui.button(
                "Unload", lambda _s, slot=slot: slot["model"] and self._server.unload_model(slot["model"]), t
            )
            slot["row"] = cocoa_ui.row(
                cocoa_ui.stack([slot["name"], slot["detail"]], spacing=2), slot["kept"], slot["unload"]
            )
            self._engine_slots.append(slot)
        server_group = cocoa_ui.group(
            [
                cocoa_ui.row("Access", self._access),
                self._address_row,
                self._key_row,
                self._pin_row,
                cocoa_ui.row(self._status_label, self._unload),
                *(slot["row"] for slot in self._engine_slots),
            ],
            heading="Model server",
            help="Serves the models below to other apps. They load on the first request. Closed to other apps, "
            "the engines Scribe uses itself, like dictation cleanup, still run and show here. Opening it to the local "
            "network restarts the server and requires the API key from every app. Other devices connect over "
            "HTTPS and find it over Bonjour; they trust it by pinning the certificate, or by installing the "
            "exported one.",
        )

        for role in models.ROLES:
            self._rows[role] = self._role_row(role)
        self._scribe_boxes = {}
        for name in ("scribe_dictation", "scribe_transcription"):
            self._scribe_boxes[name] = cocoa_ui.checkbox(
                models.ENDPOINTS[name],
                lambda s, n=name: self._endpoint_changed(n, s.state() == AppKit.NSControlStateValueOn),
                t,
            )
        roles_group = cocoa_ui.group(
            [*(row.view for row in self._rows.values()), *(cocoa_ui.row(box) for box in self._scribe_boxes.values())],
            heading="Endpoints",
            help="Turned-off endpoints answer 403 and their models never load.",
        )

        self._memory = cocoa_ui.label("", secondary=True)
        self._memory.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
        self._allow = cocoa_ui.checkbox("Allow loading anyway", lambda _s: self._allow_changed(), t)
        self._idle = NumberField(self._default_idle_changed, t, minimum=1, maximum=1440)
        self._role_idle = {
            role: cocoa_ui.popup([], lambda s, r=role: self._role_idle_picked(r, s), t, 200) for role in models.ROLES
        }
        # Why a pinned role's model couldn't be kept loaded (#165).
        self._pin_warnings = {role: warning_line() for role in models.ROLES}
        role_idle_rows = []
        for role, popup in self._role_idle.items():
            top = cocoa_ui.row(IDLE_ROLE_LABELS[role], popup)
            cell = cocoa_ui.stack([top, self._pin_warnings[role][0]], spacing=6)
            fill(top, cell)
            role_idle_rows.append(cell)
        memory_group = cocoa_ui.group(
            [
                cocoa_ui.row("Default: unload after", self._idle.field, cocoa_ui.label("minutes idle", secondary=True)),
                *role_idle_rows,
                cocoa_ui.row(self._memory),
                cocoa_ui.row(self._allow),
            ],
            heading="Memory",
            help=f"Over {models.MEMORY_LIMIT:.0%} of RAM, models can't all stay loaded at once, so they unload each "
            "other or are refused, unless allowed. A role set to Never keeps its model in memory until you unload it "
            "or turn the server off. A pinned model loads when the server starts and is never unloaded for memory "
            "or idleness.",
        )

        self._column = cocoa_ui.stack(
            [
                server_group,
                roles_group,
                self._status_group(),
                memory_group,
                self._sampling_group(),
                self._advanced_area(),
            ],
            spacing=cocoa_ui.SECTION_SPACING,
            fill=True,
        )
        for slot in self._engine_slots:
            cocoa_ui.set_row_hidden(slot["row"], True)
        self._refresh_server()
        self._refresh_roles()
        self._refresh_advanced()
        return self._column

    def _status_group(self):
        """Serving stats (#168): a period, three filters, the figures, the
        busiest clients and Clear…."""
        t = self._targets
        self._stats_period = cocoa_ui.popup(
            [("Session", "session"), ("All time", "all")], lambda _s: self._refresh_stats(), t, 100
        )
        filters = (("client", "All clients", 120), ("role", "All roles", 100), ("model", "All models", 140))
        self._stats_filters = {
            key: cocoa_ui.popup([(title, None)], lambda _s: self._refresh_stats(), t, width)
            for key, title, width in filters
        }
        figure_font = AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular)
        self._stats_values = {}
        rows = [cocoa_ui.row("", self._stats_period, *self._stats_filters.values())]
        for title, _value in stats.format_summary(stats.summarize([])):
            value = cocoa_ui.label("", secondary=True)
            value.setFont_(figure_font)
            self._stats_values[title] = value
            rows.append(cocoa_ui.row(title, value))
        self._stats_clients = cocoa_ui.stack([], spacing=2)
        self._stats_clients.setAlignment_(AppKit.NSLayoutAttributeTrailing)
        rows.append(cocoa_ui.row("By client", self._stats_clients))
        rows.append(cocoa_ui.row("", cocoa_ui.button("Clear…", lambda _s: self._clear_stats(), t)))
        return cocoa_ui.group(
            rows,
            heading="Status",
            help="How the models served: counts and timings only, never prompts or replies. Session counts from "
            "when Scribe started. Apps name themselves with the X-Scribe-Client header.",
        )

    def _stats_query(self) -> dict:
        query = {"period": self._stats_period.selectedItem().representedObject()}
        for key, popup in self._stats_filters.items():
            query[key] = popup.selectedItem().representedObject() if popup.selectedItem() else None
        return query

    def _refresh_stats(self) -> None:
        """Main thread: read and add up the stats file on a worker."""
        self._stats_serial += 1
        serial, query = self._stats_serial, self._stats_query()

        def work() -> None:
            try:
                report = stats.report(stats.store().load(), **query)
            except Exception:
                log.exception("model server: couldn't read the serving stats")
                return
            callAfter(self._stats_loaded, serial, report)

        threading.Thread(target=work, name="stats-read", daemon=True).start()

    def _stats_loaded(self, serial: int, report: dict) -> None:
        if serial != self._stats_serial:
            return
        for key, plural in (("client", "clients"), ("role", "roles"), ("model", "models")):
            popup = self._stats_filters[key]
            chosen = popup.selectedItem().representedObject() if popup.selectedItem() else None
            title = popup.itemTitleAtIndex_(0)
            values = report[plural]
            if chosen is not None and chosen not in values:
                values = [*values, chosen]
            popup.removeAllItems()
            popup.addItemWithTitle_(title)
            popup.lastItem().setRepresentedObject_(None)
            for value in values:
                popup.addItemWithTitle_(value)
                popup.lastItem().setRepresentedObject_(value)
            index = popup.indexOfItemWithRepresentedObject_(chosen) if chosen is not None else 0
            popup.selectItemAtIndex_(max(index, 0))
        for title, value in stats.format_summary(report["summary"]):
            self._stats_values[title].setStringValue_(value)
        for view in list(self._stats_clients.arrangedSubviews()):
            self._stats_clients.removeArrangedSubview_(view)
            view.removeFromSuperview()
        lines = [stats.format_client(row["name"], row) for row in report["by_client"][:5]] or [stats.DASH]
        for line in lines:
            self._stats_clients.addArrangedSubview_(cocoa_ui.label(line, secondary=True))

    def _clear_stats(self) -> None:
        if cocoa_ui.ask_yes_no(
            "Clear the serving stats?",
            "Every recorded request is deleted, for this session and all time.",
            yes_title="Clear",
            no_title="Cancel",
            destructive=True,
        ):
            try:
                stats.store().clear()
            except OSError as e:
                cocoa_ui.alert("Couldn't clear the stats", str(e))
            self._refresh_stats()

    def _default_idle_changed(self, minutes) -> None:
        models.update_server_state(lambda saved: saved.__setitem__("idle_minutes", minutes))
        self._refresh_role_idle()

    def _refresh_role_idle(self) -> None:
        default = idle_minutes_title(models.idle_minutes())
        for role, popup in self._role_idle.items():
            value = models.role_idle_minutes(role)
            items = [(f"Default ({default})", IDLE_DEFAULT), *((title, str(m)) for m, title in IDLE_CHOICES)]
            key = idle_item_key(value)
            if key not in {k for _t, k in items} and key not in (models.NEVER, models.PINNED):
                items.append((f"After {key} minutes", key))
            items.append(("Never", models.NEVER))
            items.append(("Keep loaded (pinned)", models.PINNED))
            popup.removeAllItems()
            for title, item_key in items:
                popup.addItemWithTitle_(title)
                popup.lastItem().setRepresentedObject_(item_key)
            popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(key))
            error = self._server.pin_error(role) if key == models.PINNED else None
            line, text = self._pin_warnings[role]
            set_warning(line, text, f"Couldn't keep it loaded: {error}" if error else None)
            text.setToolTip_(error)

    def _role_idle_picked(self, role: str, popup) -> None:
        key = popup.selectedItem().representedObject()
        if key == IDLE_DEFAULT:
            value = None
        elif key in (models.NEVER, models.PINNED):
            value = key
        else:
            value = float(key)
            value = int(value) if value == int(value) else value
        if value != models.role_idle_minutes(role):
            models.set_role_idle_minutes(role, value)
            self._server.refresh_pins()
        self._refresh_role_idle()

    def _sampling_group(self):
        """Per-model sampling overrides (#172) for the chat role's downloaded
        models; an empty field uses the checkpoint's value."""
        t = self._targets
        self._sampling_repo: str | None = None
        self._sampling_model = cocoa_ui.popup([], lambda _s: self._sampling_picked(), t, 300)
        self._sampling_fields: dict[str, NumberField] = {}
        rows = [cocoa_ui.row("Model", self._sampling_model)]
        for field, (low, high, integer) in models.SAMPLING_FIELDS.items():
            number = NumberField(
                lambda v, f=field: self._set_sampling(f, v),
                t,
                minimum=low,
                maximum=high,
                integer=integer,
                width=150,
                parse=lambda text, f=field: models.parse_sampling(f, text),
            )
            self._sampling_fields[field] = number
            rows.append(cocoa_ui.row(SAMPLING_LABELS[field], number.field))
        self._sampling_reset = cocoa_ui.button("Use model defaults", lambda _s: self._clear_sampling(), t)
        rows.append(cocoa_ui.row("", self._sampling_reset))
        # Speculative drafting (#193): only drafters measured faster.
        self._drafting = cocoa_ui.checkbox("", lambda _s: self._drafting_changed(), t)
        self._drafter_download = cocoa_ui.button("Download drafter", lambda _s: self._download_drafter(), t)
        rows.append(cocoa_ui.row("Speculative drafting", self._drafting, self._drafter_download))
        return cocoa_ui.group(
            rows,
            heading="Per-model settings",
            help="Sampling applies when a client sends none of its own. Drafting speeds up decoding and only lists "
            "drafters measured faster on this Mac's engine.",
        )

    def _sampling_choices(self) -> list[str]:
        downloaded = [
            repo for repo in models.role_choices("chat", self._status.cached_ids()) if self._status.downloaded(repo)
        ]
        assigned = models.assigned("chat")
        if assigned in downloaded:
            downloaded.remove(assigned)
            downloaded.insert(0, assigned)
        return downloaded

    def _refresh_sampling(self) -> None:
        choices = self._sampling_choices()
        popup = self._sampling_model
        popup.removeAllItems()
        for repo in choices:
            popup.addItemWithTitle_(repo)
            popup.lastItem().setRepresentedObject_(repo)
        if self._sampling_repo not in choices:
            self._sampling_repo = choices[0] if choices else None
        if self._sampling_repo is None:
            popup.addItemWithTitle_("No chat models downloaded")
            popup.setEnabled_(False)
        else:
            popup.setEnabled_(True)
            popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(self._sampling_repo))
        self._refresh_sampling_fields()

    def _refresh_sampling_fields(self) -> None:
        repo = self._sampling_repo
        checkpoint = models.checkpoint_sampling(repo) if repo else {}
        overrides = models.sampling_overrides(repo) if repo else {}
        for field, number in self._sampling_fields.items():
            number.field.setPlaceholderString_(models.sampling_placeholder(field, checkpoint) if repo else "")
            number.set_value(overrides.get(field))
            number.field.setEnabled_(repo is not None)
        self._sampling_reset.setEnabled_(bool(overrides))
        self._refresh_drafting()

    def _refresh_drafting(self) -> None:
        repo = self._sampling_repo
        drafter = models.drafter_for(repo) if repo else None
        if drafter is None:
            self._drafting.setTitle_("No measured drafter for this model")
            self._drafting.setState_(0)
            self._drafting.setEnabled_(False)
            self._drafter_download.setHidden_(True)
            return
        self._drafting.setTitle_(f"Draft with {drafter}")
        self._drafting.setState_(1 if models.drafting_enabled(repo) else 0)
        self._drafting.setEnabled_(True)
        self._drafter_download.setHidden_(models.is_downloaded(drafter) or models.is_downloading(drafter))
        self._drafter_download.setEnabled_(self._downloader.active_repo is None)

    def _drafting_changed(self) -> None:
        repo = self._sampling_repo
        if repo is None or models.drafter_for(repo) is None:
            return
        models.set_drafting_enabled(repo, bool(self._drafting.state()))
        self._server.restart_model(repo)
        self._refresh_drafting()

    def _download_drafter(self) -> None:
        drafter = models.drafter_for(self._sampling_repo) if self._sampling_repo else None
        if drafter is None or self._downloader.active_repo is not None:
            return
        self._downloader.start(drafter)
        self._refresh_drafting()

    def _sampling_picked(self) -> None:
        self._sampling_repo = self._sampling_model.selectedItem().representedObject()
        self._refresh_sampling_fields()

    def _set_sampling(self, field: str, value) -> None:
        if self._sampling_repo is None:
            return
        models.set_sampling_override(self._sampling_repo, field, value)
        self._refresh_sampling_fields()

    def _clear_sampling(self) -> None:
        if self._sampling_repo is None:
            return
        models.clear_sampling_overrides(self._sampling_repo)
        self._refresh_sampling_fields()

    def _advanced_area(self):
        t = self._targets
        self._port = NumberField(lambda v: self._set_advanced("port", v), t, minimum=1024, maximum=65535)
        self._lan_port = NumberField(lambda v: self._set_advanced("lan_port", v), t, minimum=1024, maximum=65535)
        self._origins = ListField(lambda v: self._set_advanced("allowed_origins", v), t, validate=validate_origins)
        network = cocoa_ui.group(
            [
                cocoa_ui.row("Port", self._port.field),
                cocoa_ui.row("LAN port", self._lan_port.field),
                cocoa_ui.row("Allowed browser origins", self._origins.view),
            ],
            heading="Network",
            help="Takes effect the next time the server starts (turn Access off and on). Browser origins are "
            "exact, one per line, such as http://localhost:3000; any other page gets 403.",
        )
        return advanced_area([network], self._reset_advanced, t)

    def _set_advanced(self, key: str, value) -> None:
        models.update_server_state(lambda saved: saved.__setitem__(key, value))
        self._refresh_advanced()

    def _reset_advanced(self) -> None:
        def change(saved: dict) -> None:
            for key in ADVANCED_KEYS:
                saved.pop(key, None)

        models.update_server_state(change)
        self._refresh_advanced()

    def _refresh_advanced(self) -> None:
        self._port.set_value(models.port())
        self._lan_port.set_value(models.lan_port())
        self._origins.set_values(models.allowed_origins())

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._shown = True
        self._server.add_listener(self._refresh_server)
        self._status.add_listener(self._status_changed)
        self._refresh_server()
        self._status.rescan()
        self._refresh_stats()
        self._stats_repeater.start()
        self._engines_repeater.start()

    def did_hide(self) -> None:
        self._shown = False
        self._stats_repeater.stop()
        self._engines_repeater.stop()
        self._server.remove_listener(self._refresh_server)
        self._status.remove_listener(self._status_changed)

    def _status_changed(self) -> None:
        self._refresh_roles()

    # --- refreshing ----------------------------------------------------------

    def _access_value(self) -> str:
        if not models.enabled():
            return ACCESS_OFF
        return ACCESS_LAN if models.lan_access() else ACCESS_LOCAL

    def _access_picked(self) -> None:
        value = self._access.selectedItem().representedObject()
        if value == self._access_value():
            return
        if value == ACCESS_OFF:
            # lan_access is kept for next time.
            self._server.set_enabled(False)
        else:
            lan = value == ACCESS_LAN
            if models.lan_access() != lan:
                self._server.set_lan_access(lan)  # restarts a running server
            if not models.enabled():
                self._server.set_enabled(True)
        self._refresh_server()

    def _first_url(self) -> str | None:
        urls = self._server.lan_urls()
        return urls[0] if urls else None

    @staticmethod
    def _copy(text: str | None) -> None:
        if not text:
            return
        board = AppKit.NSPasteboard.generalPasteboard()
        board.clearContents()
        board.setString_forType_(text, AppKit.NSPasteboardTypeString)

    def _export_certificate(self) -> None:
        """Save the local CA as a .pem for other devices to install."""
        from snoozy_scribe import identity
        from snoozy_scribe.server import certificate

        path = cocoa_ui.save_path(f"{identity.APP_NAME} Local CA.pem", "pem")
        if path is None:
            return
        try:
            with open(path, "wb") as f:
                f.write(certificate.ca_pem())
        except OSError as e:
            cocoa_ui.alert("Couldn't export the certificate", str(e))

    def _regenerate(self) -> None:
        if cocoa_ui.ask_yes_no(
            "Regenerate the API key?",
            "Apps and devices using the current key will stop working until they get the new one.",
            yes_title="Regenerate",
            no_title="Cancel",
            destructive=True,
        ):
            self._server.regenerate_api_key()

    def _refresh_server(self) -> None:
        access = self._access_value()
        self._access.selectItemAtIndex_(self._access.indexOfItemWithRepresentedObject_(access))
        lan = access == ACCESS_LAN
        for row in (self._address_row, self._key_row, self._pin_row):
            cocoa_ui.set_row_hidden(row, not lan)
        urls = self._server.lan_urls()
        self._address.setStringValue_(urls[0] if urls else "Shown while the server runs")
        self._address_more.setStringValue_("\n".join(urls[1:]))
        self._address_more.setHidden_(len(urls) < 2)
        self._copy_address.setEnabled_(bool(urls))
        key = self._server.api_key()
        self._key.setStringValue_(key or "Created when the server starts")
        self._copy_key.setEnabled_(key is not None)
        pin = self._server.lan_pin()
        self._pin.setStringValue_(pin or "Shown while the server runs")
        self._copy_pin.setEnabled_(pin is not None)
        self._idle.set_value(models.idle_minutes())
        self._refresh_role_idle()
        self._status_label.setStringValue_(self._server.status_label())
        self._refresh_engines()

    def _refresh_engines(self) -> None:
        """Main thread: read the running engines on a worker (#165)."""
        self._engines_serial += 1
        serial = self._engines_serial

        def work() -> None:
            try:
                rows = self._server.engines()
            except Exception:
                log.exception("model server: couldn't read the running engines")
                return
            callAfter(self._engines_loaded, serial, rows)

        threading.Thread(target=work, name="engines-read", daemon=True).start()

    def _engines_loaded(self, serial: int, rows: list[dict]) -> None:
        if serial != self._engines_serial:
            return
        for index, slot in enumerate(self._engine_slots):
            row = rows[index] if index < len(rows) else None
            slot["model"] = row["model"] if row else None
            cocoa_ui.set_row_hidden(slot["row"], row is None)
            if row is None:
                continue
            slot["name"].setStringValue_(short(row["model"]))
            slot["name"].setToolTip_(row["model"])
            slot["detail"].setStringValue_(engine_detail(row))
            slot["kept"].setHidden_(not row["pinned"])
            slot["unload"].setHidden_(row["pinned"])
        # "Unload models" stops the unpinned engines: hidden when there are none.
        self._unload.setHidden_(not any(not row["pinned"] for row in rows))
        self._status_label.setStringValue_(self._server.status_label())

    def _endpoint_changed(self, name: str, on: bool) -> None:
        models.set_endpoint_enabled(name, on)
        if name in models.ROLES:
            # Turned off: stop that role's model's engine, unless another
            # role still serves it (#165). Either way, pins follow.
            repo = models.assigned(name)
            stop = not on and repo and not self._still_served(repo)
            self._server.replace_model(repo if stop else None)
        self._refresh_roles()

    @staticmethod
    def _still_served(repo: str) -> bool:
        """Whether an enabled role is assigned `repo`."""
        return any(models.assigned(r) == repo and models.endpoint_enabled(r) for r in models.ROLES)

    def _refresh_roles(self) -> None:
        for row in self._rows.values():
            row.refresh()
        for name, box in self._scribe_boxes.items():
            box.setState_(AppKit.NSControlStateValueOn if models.endpoint_enabled(name) else AppKit.NSControlStateValueOff)
        self._refresh_memory()
        self._refresh_sampling()

    def _has_override(self, role: str) -> bool:
        saved = models.server_state().get("models")
        return isinstance(saved, dict) and role in saved

    def _refresh_memory(self) -> None:
        status = self._status
        scan = status.scan
        if scan is None:
            self._memory.setStringValue_("Assigned models: measuring…")
            return
        total, missing, unknown = 0, False, False
        enabled = [role for role in models.ROLES if models.endpoint_enabled(role)]
        for repo in dict.fromkeys(r for r in (models.assigned(role) for role in enabled) if r):
            if status.downloaded(repo):
                total += status.size_on_disk(repo) or 0
            elif status.remote.get(repo) is not None:
                total += status.remote[repo]
                missing = True
            else:
                unknown = True
        ram = scan["ram"]
        limit = ram * models.MEMORY_LIMIT
        text = f"Assigned models: {format_gb(total)} of {format_gb(ram)} RAM (limit {format_gb(int(limit))})"
        if missing:
            text += ", incl. not downloaded"
        if unknown:
            text += ", some size unknown"
        over = total > limit
        self._memory.setStringValue_(text)
        self._memory.setTextColor_(
            AppKit.NSColor.systemOrangeColor() if over else AppKit.NSColor.secondaryLabelColor()
        )
        allowed = models.allow_over_memory()
        self._allow.setState_(AppKit.NSControlStateValueOn if allowed else AppKit.NSControlStateValueOff)
        self._allow.setEnabled_(over or allowed)

    # --- actions -------------------------------------------------------------

    def _reassigned(self, role: str, old_model: str | None) -> None:
        """`role` moved off `old_model`: stop only that model's engine, unless
        another role still serves it (#165), then pin per the new choice."""
        stop = old_model and old_model != models.assigned(role) and not self._still_served(old_model)
        self._server.replace_model(old_model if stop else None)
        self._refresh_roles()

    def _download_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_download:
            previous = self._last_download
            finished, self._last_download = previous is not None and active is None, active
            if finished:
                self._server.refresh_pins()
                # A drafter landed (#193): its model's engine restarts to load it.
                for model, drafter in models.KNOWN_DRAFTERS.items():
                    if drafter == previous and models.is_downloaded(drafter):
                        self._server.restart_model(model)
        if self._shown:
            self._refresh_drafting()

    def _assign(self, role: str, repo: str | None) -> None:
        old = models.assigned(role)

        def change(saved):
            assigned = saved.get("models") if isinstance(saved.get("models"), dict) else {}
            assigned[role] = repo
            saved["models"] = assigned

        models.update_server_state(change)
        self._reassigned(role, old)

    def _reset(self, role: str) -> None:
        old = models.assigned(role)

        def change(saved):
            assigned = saved.get("models")
            if isinstance(assigned, dict):
                assigned.pop(role, None)
                if not assigned:
                    saved.pop("models")

        models.update_server_state(change)
        self._reassigned(role, old)

    def _allow_changed(self) -> None:
        allowed = self._allow.state() == AppKit.NSControlStateValueOn

        def change(saved):
            saved["allow_over_memory"] = allowed

        models.update_server_state(change)
        self._refresh_memory()
