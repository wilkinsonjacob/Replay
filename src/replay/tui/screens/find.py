from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option


class FindScreen(ModalScreen[int | None]):
    BINDINGS = [
        Binding("escape", "dismiss", "Cancel"),
        Binding("up", "move(-1)", priority=True),
        Binding("down", "move(1)", priority=True),
    ]
    DEFAULT_CSS = """
    FindScreen { align: center middle; background: transparent; }
    FindScreen Vertical {
        width: 76; max-width: 95%; height: 18; max-height: 95%;
        background: $surface; border: round $primary;
    }
    FindScreen Static { padding: 0 1; color: $text-muted; }
    """

    def __init__(
        self, prompt: str, choices: dict[int, str], *, number: bool = False
    ) -> None:
        """Initialize the stage search modal."""
        super().__init__()
        self.prompt = prompt
        self.choices = choices
        self.number = number

    def compose(self) -> ComposeResult:
        """Compose the search input and result list."""
        with Vertical():
            yield Input(
                placeholder=self.prompt, type="integer" if self.number else "text"
            )
            yield OptionList()
            yield Static()

    def on_mount(self) -> None:
        """Populate the initial list of choices."""
        self._filter("")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter choices as the search query changes."""
        self._filter(event.value.strip().casefold())

    def _filter(self, query: str) -> None:
        """Update the option list to match the query."""
        results = self.query_one(OptionList)
        results.clear_options()
        for key, label in self.choices.items():
            if self.number and query:
                if str(key) != query.lstrip("0"):
                    continue
            elif query not in label.casefold():
                continue
            results.add_option(Option(Text(label), id=str(key)))
        results.highlighted = 0 if results.option_count else None
        self.query_one(Static).update(
            "↑ ↓ Select · Enter Go · Esc Cancel"
            if results.option_count
            else "No matches"
        )

    def action_move(self, step: int) -> None:
        """Move the highlighted option up or down."""
        results = self.query_one(OptionList)
        if results.highlighted is not None:
            results.highlighted = (results.highlighted + step) % results.option_count

    def on_input_submitted(self) -> None:
        """Select the highlighted option when Enter is pressed."""
        self.query_one(OptionList).action_select()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dismiss the modal with the chosen stage ID."""
        if event.option_id:
            self.dismiss(int(event.option_id))
