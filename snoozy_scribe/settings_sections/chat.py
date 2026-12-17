"""Settings › Chat: the Chat window's settings and the sampling values the
server fills in for chat requests.

Sampling overrides are per repo (#172), in the `server` dict of
data/dictation-state.json. The Chat window talks to the gateway, so it needs
Sharing open to this Mac, with its Chat endpoint on; while it's closed a
line says so (#222 would lift this). The window's default model is its own
setting (chat_client.default_model), separate from Sharing's chat role.
Main thread only.
"""

from __future__ import annotations

from collections.abc import Callable

from snoozy_scribe import chat_client, cocoa_ui, model_library
from snoozy_scribe.model_library import TEXT
from snoozy_scribe.server import models
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.settings_sections.controls import NumberField
from snoozy_scribe.settings_sections.model_picker import ModelPickerRow, ModelStatus

SAMPLING_LABELS = {"temperature": "Temperature", "top_p": "Top P", "top_k": "Top K"}
SERVER_OFF = "The Chat window needs Sharing open to this Mac."
ENDPOINT_OFF = "The Chat window needs Sharing's Chat endpoint on."


class ChatSection:
    title = "Chat"
    symbol = "bubble.left.and.bubble.right"

    def __init__(
        self, server: ServerController, status: ModelStatus, show_section: Callable[[str], None] | None = None
    ) -> None:
        self._server = server
        self._status = status
        self._show_section = show_section
        self._targets: list = []

    # --- build ---------------------------------------------------------------

    def build(self):
        column = cocoa_ui.stack(
            [self._window_group(), self._sampling_group()], spacing=cocoa_ui.SECTION_SPACING, fill=True
        )
        self._refresh()
        return column

    def _window_group(self):
        self._picker = ModelPickerRow(
            "Default model",
            self._status,
            self._targets,
            choices=lambda: model_library.choices(TEXT, models.default_model("chat"), cached=self._status.cached_kinds()),
            current=chat_client.default_model,
            default=lambda: models.default_model("chat"),
            has_override=chat_client.has_default_model,
            on_pick=chat_client.set_default_model,
            on_reset=lambda: chat_client.set_default_model(None),
            kind=TEXT,
            reveal_models=lambda: self._show_section and self._show_section("Models"),
        )
        self._off_label = cocoa_ui.label(SERVER_OFF, size=12, secondary=True)
        self._open_sharing = cocoa_ui.button(
            "Open Sharing", lambda _s: self._show_section and self._show_section("Sharing"), self._targets
        )
        self._off_row = cocoa_ui.row(self._off_label, self._open_sharing)
        return cocoa_ui.group(
            [self._picker.view, self._off_row],
            heading="Chat window",
            help="The model a new chat starts with; the window's Model menu lists the other downloaded text models. "
            "Separate from Sharing's chat model, which is for other apps. The window talks to the model server, so "
            "it needs Sharing open to this Mac, with its Chat endpoint on.",
        )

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
        return cocoa_ui.group(
            rows,
            heading="Sampling",
            help="What the server fills in for any chat request that sends none, so these apply to other apps' "
            "requests too, not just the Chat window. Requests that send their own keep them.",
        )

    def _sampling_choices(self) -> list[str]:
        downloaded = [
            repo
            for repo in model_library.choices(TEXT, models.default_model("chat"), cached=self._status.cached_kinds())
            if self._status.downloaded(repo)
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

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._server.add_listener(self._refresh_server)
        self._status.add_listener(self._refresh_status)
        self._refresh()
        self._status.rescan()

    def did_hide(self) -> None:
        self._server.remove_listener(self._refresh_server)
        self._status.remove_listener(self._refresh_status)

    # --- refreshing ----------------------------------------------------------

    def _refresh(self) -> None:
        self._refresh_server()
        self._refresh_status()

    def _refresh_status(self) -> None:
        self._picker.refresh()
        self._refresh_sampling()

    def _refresh_server(self) -> None:
        server_on = self._server.running and chat_client.server_endpoint() is not None
        endpoint_on = models.endpoint_enabled("chat")
        self._off_label.setStringValue_(SERVER_OFF if not server_on else ENDPOINT_OFF)
        cocoa_ui.set_row_hidden(self._off_row, server_on and endpoint_on)
