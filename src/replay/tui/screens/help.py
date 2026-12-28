from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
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
        background: transparent;
    }
    
    #help-dialog {
        width: 56;
        max-height: 95%;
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
        """Compose the help dialog layout."""
        with VerticalScroll(id="help-dialog"):
            yield Static(
                "Keyboard Shortcuts",
                id="help-title",
            )
            yield Static(
                "NAVIGATION\n"
                "  ↑ / ↓     Move in the stage list\n"
                "  Home/End  First / last stage in the pipeline\n"
                "  /         Search stages, including folded groups\n"
                "  g         Jump to a stage by number\n"
                "  [ / ]     Previous / next stage from any panel\n"
                "  Enter     Focus the inspector from a stage\n"
                "  Esc       Cancel loading or return to stages\n"
                "  ← / →     Collapse / expand group\n"
                "  z / x     Collapse / expand all groups\n"
                "  s         Return to the stage list\n"
                "  f         Hide / show the sidebar\n"
                "  Tab       Cycle widget focus\n"
                "\n"
                "INSPECTOR\n"
                "  1         Data rows at this stage\n"
                "  2         SQL with changed lines highlighted\n"
                "  3         Row changes, timing and diagnostics\n"
                "            (with culprit-row drill-down buttons)\n"
                "  4         Added, removed and retyped columns\n"
                "\n"
                "EDIT & FORK\n"
                "  e         Open SQL Edit & Fork scratchpad\n"
                "  Ctrl+L    Toggle SQL syntax highlighting (saved)\n"
                "  F2        Format SQL (undoable)\n"
                "  Ctrl+S    Save SQL script to a .sql file\n"
                "  Prev/Next Cycle through tried fork history\n"
                "\n"
                "DATA GRID\n"
                "  Enter     Cell or column actions\n"
                "  /         Search data\n"
                "  Ctrl+F    Add a filter\n"
                "  c         Column selector\n"
                "  Space     Inspect full cell value\n"
                "  y         Copy value\n"
                "  Esc       Close the active menu or return\n"
                "  Ctrl+R    Clear all\n"
                "  p         Previous page\n"
                "  n         Next page\n"
                "\n"
                "APPLICATION\n"
                "  ,         Settings (defaults for next launch)\n"
                "  ?         Keyboard shortcuts\n"
                "  q         Quit\n"
                "\n"
                "Pipeline badges flag row fanout, low match rates,\n"
                "large filter drops, empty results and schema shifts.",
                markup=False,
            )
            yield Static(
                "Press Esc or ? to close",
                id="help-footer",
            )
