import json
from dataclasses import asdict, dataclass
from pathlib import Path

import typer
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Select, Static

TABS = {
    "data-tab": "Data",
    "sql-tab": "SQL",
    "metrics-tab": "Metrics",
    "schema-tab": "Schema",
}


def settings_path() -> Path:
    """Return the path to the persisted settings file."""
    return Path(typer.get_app_dir("Replay")) / "settings.json"


@dataclass(frozen=True)
class Settings:
    page_size: int = 100
    sidebar_width: int | None = None
    theme: str = "textual-dark"
    startup: str = "data-tab"
    syntax_highlighting: bool = True

    def __post_init__(self) -> None:
        """Validate display settings values."""
        if type(self.page_size) is not int or self.page_size < 1:
            raise ValueError("Page size must be positive.")
        width = self.sidebar_width
        if width is not None and (type(width) is not int or not 25 <= width <= 44):
            raise ValueError("Use 25–44 columns or leave width blank.")
        if self.startup not in TABS or not isinstance(self.theme, str):
            raise ValueError("Invalid display settings.")
        if not isinstance(self.syntax_highlighting, bool):
            raise ValueError("Invalid display settings.")

    def save(self) -> None:
        """Persist settings to disk in Replay's configuration directory."""
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls) -> "Settings":
        """Load saved settings or fall back to defaults."""
        try:
            return cls(**json.loads(settings_path().read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return cls()


class SettingsScreen(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "Cancel")]
    DEFAULT_CSS = """
    SettingsScreen { align: center middle; background: transparent; }
    SettingsScreen VerticalScroll {
        width: 52; max-width: 95%; height: auto; max-height: 95%;
        background: $surface; border: round $primary; padding: 0 2;
    }
    SettingsScreen Horizontal { height: auto; align-horizontal: right; }
    SettingsScreen #error { color: $error; }
    """

    def compose(self) -> ComposeResult:
        """Compose the settings form."""
        saved = Settings.load()
        themes = self.app.available_themes
        theme = saved.theme if saved.theme in themes else self.app.theme
        with VerticalScroll():
            yield Static("[b]Settings · applies on next launch[/b]")
            yield Static("Rows per page")
            yield Input(str(saved.page_size), type="integer", id="rows")
            yield Static("Sidebar width (25–44 columns)")
            yield Input(
                str(saved.sidebar_width or ""),
                placeholder="Automatic",
                type="integer",
                id="width",
            )
            yield Static("Theme")
            yield Select(
                [(name, name) for name in themes],
                value=theme,
                allow_blank=False,
                id="theme",
            )
            yield Static("Startup tab")
            yield Select(
                [(name, key) for key, name in TABS.items()],
                value=saved.startup,
                allow_blank=False,
                id="startup",
            )
            yield Checkbox(
                "SQL syntax highlighting",
                value=saved.syntax_highlighting,
                id="syntax",
            )
            yield Static(id="error", markup=False)
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Save", variant="primary", id="save")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Save validated settings or dismiss the dialog."""
        if event.button.id != "save":
            self.dismiss()
            return
        width = self.query_one("#width", Input).value
        try:
            settings = Settings(
                int(self.query_one("#rows", Input).value or "0"),
                int(width) if width else None,
                str(self.query_one("#theme", Select).value),
                str(self.query_one("#startup", Select).value),
                self.query_one("#syntax", Checkbox).value,
            )
            settings.save()
        except (ValueError, OSError) as exc:
            self.query_one("#error", Static).update(str(exc))
            return
        self.dismiss()
