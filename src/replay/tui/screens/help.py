from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static


class HelpScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("?", "dismiss", "Close"),
    ]

    DEFAULT_CSS = """
    HelpScreen {
        align: center middle;
        background: $background 70%;
    }
    
    #help-dialog {
        width: 48;
        max-width: 95%;
        height: auto;
        padding: 1 2;
        border: round $primary;
        background: $surface;
    }
    
    #help-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    
    #help-footer {
        margin-top: 1;
        color: $text-muted;
        content-align: center middle;
    }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="help-dialog"):
            yield Static(
                "Keyboard Shortcuts",
                id="help-title",
            )
            yield Static(
                "NAVIGATION\n"
                "  ↑ / ↓     Navigate stages\n"
                "  ← / →     Collapse / expand group\n"
                "  s         Focus stage navigator\n"
                "  Tab       Cycle widget focus\n"
                "\n"
                "INSPECTOR\n"
                "  1         Data\n"
                "  2         SQL\n"
                "  3         Metrics\n"
                "  4         Schema\n"
                "\n"
                "PAGINATION\n"
                "  p         Previous page\n"
                "  n         Next page\n"
                "\n"
                "APPLICATION\n"
                "  ?         Keyboard shortcuts\n"
                "  q         Quit",
                markup=False,
            )
            yield Static(
                "Press Esc or ? to close",
                id="help-footer",
            )
